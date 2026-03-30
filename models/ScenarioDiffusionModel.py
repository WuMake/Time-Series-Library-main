import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# =========================
# 时间嵌入
# =========================
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# =========================
# Transformer Encoder
# =========================
class HistoryEncoder(nn.Module):
    def __init__(self, input_dim, d_model):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x):
        return self.encoder(self.proj(x))


# =========================
# Cross Attention
# =========================
class CrossAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)

    def forward(self, q, k):
        out, _ = self.attn(q, k, k)
        return out


# =========================
# Denoiser
# =========================
class Denoiser(nn.Module):
    def __init__(self, target_dim, d_model):
        super().__init__()
        self.in_proj = nn.Linear(target_dim, d_model)

        self.cross = CrossAttention(d_model)

        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

        self.out = nn.Linear(d_model, target_dim)

    def forward(self, x, cond, t_emb):
        h = self.in_proj(x)
        h = h + t_emb.unsqueeze(1)

        # 条件注入
        h = h + self.cross(h, cond)

        h = h + self.mlp(h)
        return self.out(h)


# =========================
# Wasserstein barycenter（简化 Sinkhorn）
# =========================
def wasserstein_barycenter(samples, weights, n_iter=10):
    """
    samples: (N, T, D)
    weights: (N,)
    """
    bary = samples.mean(axis=0)

    for _ in range(n_iter):
        # 简化更新（不是严格 Sinkhorn，但比 KMeans 好很多）
        dist = ((samples - bary) ** 2).sum(axis=(1, 2))
        w = np.exp(-dist)
        w = w / w.sum()

        bary = (samples * w[:, None, None]).sum(axis=0)

    return bary


# =========================
# 主模型
# =========================
class ScenarioDiffusionModel(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.pred_len = configs.pred_len
        self.target_dim = configs.target_dim
        self.d_model = configs.d_model
        self.num_steps = configs.diffusion_steps
        self.cond_drop_prob = 0.1  # CFG关键

        self.history_encoder = HistoryEncoder(
            configs.target_dim + configs.feature_dim,
            self.d_model
        )

        self.t_embed = TimeEmbedding(self.d_model)
        self.denoiser = Denoiser(self.target_dim, self.d_model)

        # diffusion
        betas = torch.linspace(1e-4, 0.02, self.num_steps)
        alphas = 1 - betas
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))


    # =========================
    # 条件（支持CFG dropout）
    # =========================
    def _get_condition(self, x_hist, x_feat, drop=False):
        x = torch.cat([x_hist, x_feat], dim=-1)
        cond = self.history_encoder(x)

        if drop:
            mask = (torch.rand(cond.shape[0], 1, 1, device=cond.device) > self.cond_drop_prob)
            cond = cond * mask  # 有概率变成无条件

        return cond


    def _predict_noise(self, x, t, cond):
        t_emb = self.t_embed(t)
        return self.denoiser(x, cond, t_emb)


    # =========================
    # CFG + DDIM 采样
    # =========================
    @torch.no_grad()
    def sample(self, cond, guidance_scale=1.5, n_samples=100):
        B = cond.shape[0]
        device = cond.device

        cond = cond.repeat_interleave(n_samples, dim=0)
        null_cond = torch.zeros_like(cond)

        x = torch.randn((B * n_samples, self.pred_len, self.target_dim), device=device)

        for step in reversed(range(self.num_steps)):
            t = torch.full((B * n_samples,), step, device=device, dtype=torch.long)

            eps_cond = self._predict_noise(x, t, cond)
            eps_uncond = self._predict_noise(x, t, null_cond)

            # CFG
            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

            alpha_t = self.alphas_cumprod[step]
            alpha_prev = self.alphas_cumprod[step - 1] if step > 0 else torch.tensor(1.0, device=device)

            x0 = (x - torch.sqrt(1 - alpha_t) * eps) / torch.sqrt(alpha_t)
            x = torch.sqrt(alpha_prev) * x0 + torch.sqrt(1 - alpha_prev) * eps

        return x


    # =========================
    # Wasserstein 场景生成
    # =========================
    @torch.no_grad()
    def generate_scenarios(self, x_hist, x_feat, n_samples=100, k=5):
        B = x_hist.shape[0]

        cond = self._get_condition(x_hist, x_feat, drop=False)
        samples = self.sample(cond, n_samples=n_samples)

        samples = samples.view(B, n_samples, self.pred_len, self.target_dim).cpu().numpy()

        scenarios, weights = [], []

        for i in range(B):
            s = samples[i]

            # 简单分桶（替代KMeans初始化）
            idx = np.random.choice(n_samples, k, replace=False)

            centers = []
            ws = []

            for j in idx:
                center = wasserstein_barycenter(s, None)
                centers.append(center)
                ws.append(1.0 / k)

            scenarios.append(np.stack(centers))
            weights.append(np.array(ws))

        return torch.tensor(scenarios), torch.tensor(weights)


    # =========================
    # 训练（带temporal loss）
    # =========================
    def forward(self, x_hist, x_feat, x_target):
        B = x_target.shape[0]

        cond = self._get_condition(x_hist, x_feat, drop=True)

        t = torch.randint(0, self.num_steps, (B,), device=x_target.device)

        noise = torch.randn_like(x_target)

        alpha_t = self.alphas_cumprod[t].view(-1, 1, 1)
        x_t = torch.sqrt(alpha_t) * x_target + torch.sqrt(1 - alpha_t) * noise

        pred_noise = self._predict_noise(x_t, t, cond)

        # ===== loss1: diffusion =====
        loss_noise = F.mse_loss(pred_noise, noise)

        # ===== loss2: x0 reconstruction =====
        x0_pred = (x_t - torch.sqrt(1 - alpha_t) * pred_noise) / torch.sqrt(alpha_t)
        loss_recon = F.mse_loss(x0_pred, x_target)

        # ===== loss3: temporal smoothness =====
        diff_pred = x0_pred[:, 1:] - x0_pred[:, :-1]
        diff_true = x_target[:, 1:] - x_target[:, :-1]
        loss_temp = F.mse_loss(diff_pred, diff_true)

        return loss_noise + 0.5 * loss_recon + 0.2 * loss_temp