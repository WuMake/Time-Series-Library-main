import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeStepEmbedding(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim

    def forward(self, timesteps):
        device = timesteps.device
        half = self.emb_dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=device).float() / max(half - 1, 1)
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.emb_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResidualMLPBlock(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class Model(nn.Module):
    """
    Conditional diffusion model for multivariate wind-power scenario generation.
    Output is a generated future trajectory with length `pred_len`.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.target_dim = getattr(configs, "scenario_target_dim", configs.c_out)
        self.d_model = configs.d_model
        self.dropout = configs.dropout

        self.num_steps = getattr(configs, "diffusion_steps", 100)
        beta_start = getattr(configs, "diffusion_beta_start", 1e-4)
        beta_end = getattr(configs, "diffusion_beta_end", 2e-2)

        # Value + time embedding
        # Context uses all observed features (targets + conditions)
        self.value_embed = nn.LazyLinear(self.d_model)
        # Denoiser state is target-only trajectory
        self.target_embed = nn.LazyLinear(self.d_model)
        self.time_embed = nn.Linear(5, self.d_model)
        self.context_encoder = nn.GRU(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=1,
            batch_first=True,
        )

        # Diffusion step embedding
        self.timestep_embed = SinusoidalTimeStepEmbedding(self.d_model)
        self.timestep_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        # Denoiser network
        denoiser_depth = getattr(configs, "diffusion_denoiser_depth", 4)
        self.denoiser_blocks = nn.ModuleList(
            [ResidualMLPBlock(self.d_model, self.dropout) for _ in range(denoiser_depth)]
        )
        self.out_proj = nn.Linear(self.d_model, self.target_dim)

        # Diffusion schedule buffers
        betas = torch.linspace(beta_start, beta_end, self.num_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    @staticmethod
    def _extract(a, t, x_shape):
        out = a.gather(-1, t)
        return out.reshape(x_shape[0], *((1,) * (len(x_shape) - 1)))

    def _build_context(self, x_enc, x_mark_enc):
        x_mark_enc = x_mark_enc[:, :, :5]
        h = self.value_embed(x_enc) + self.time_embed(x_mark_enc)
        _, hn = self.context_encoder(h)
        return hn[-1]  # [B, d_model]

    def _predict_noise(self, x_t, t, x_enc, x_mark_enc, x_mark_dec):
        context = self._build_context(x_enc, x_mark_enc)  # [B, d]
        future_mark = x_mark_dec[:, -self.pred_len:, :5]
        h = self.target_embed(x_t) + self.time_embed(future_mark)

        t_emb = self.timestep_mlp(self.timestep_embed(t))  # [B, d]
        cond = context + t_emb
        h = h + cond.unsqueeze(1)

        for block in self.denoiser_blocks:
            h = block(h)
        return self.out_proj(h)

    def q_sample(self, x_start, t, noise):
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ab * x_start + sqrt_one_minus_ab * noise

    def diffusion_loss(self, x_enc, x_mark_enc, x_target, x_mark_dec):
        b = x_target.shape[0]
        t = torch.randint(0, self.num_steps, (b,), device=x_target.device, dtype=torch.long)
        noise = torch.randn_like(x_target)
        x_t = self.q_sample(x_target, t, noise)
        noise_pred = self._predict_noise(x_t, t, x_enc, x_mark_enc, x_mark_dec)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(self, x_enc, x_mark_enc, x_mark_dec):
        b = x_enc.shape[0]
        x_t = torch.randn((b, self.pred_len, self.target_dim), device=x_enc.device)

        for step in reversed(range(self.num_steps)):
            t = torch.full((b,), step, device=x_enc.device, dtype=torch.long)
            noise_pred = self._predict_noise(x_t, t, x_enc, x_mark_enc, x_mark_dec)

            alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
            x0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)

            if step == 0:
                x_t = x0_pred
            else:
                t_prev = torch.full((b,), step - 1, device=x_enc.device, dtype=torch.long)
                alpha_bar_prev = self._extract(self.alphas_cumprod, t_prev, x_t.shape)
                x_t = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1.0 - alpha_bar_prev) * noise_pred

        return x_t

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        return self.sample(x_enc, x_mark_enc, x_mark_dec)
