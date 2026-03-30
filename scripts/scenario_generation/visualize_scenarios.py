import argparse
import os
import hashlib
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize compressed scenarios and future-day coverage")
    parser.add_argument("--result_dir", type=str, required=True, help="Path to results/<setting> directory")
    parser.add_argument("--generated_file", type=str, default="scenario_generated.npy", help="Expected shape [N,K,L,C] or [N,L,C]")
    parser.add_argument("--true_file", type=str, default="scenario_true.npy", help="Expected shape [N,L,C]")
    parser.add_argument("--dates_file", type=str, default="scenario_pred_dates.npy", help="Optional dates file shape [N,L]")
    parser.add_argument("--save_dir", type=str, default="")
    parser.add_argument("--feature_names", type=str, default="active_power_kw")
    parser.add_argument("--num_plot_scenarios", type=int, default=6)
    parser.add_argument("--compress_n", type=int, default=12)
    parser.add_argument("--future_cluster_n", type=int, default=8)
    parser.add_argument("--topk_days", type=int, default=3)
    parser.add_argument("--kmeans_iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def safe_name(text, max_len=24):
    s = "".join(ch if (ch.isalnum() or ch in ["_", "-"]) else "_" for ch in str(text)).strip("_")
    if not s:
        s = "x"
    if len(s) > max_len:
        h = hashlib.md5(s.encode("utf-8")).hexdigest()[:8]
        s = s[: max_len - 9] + "_" + h
    return s


def compute_metrics(pred, true, eps=1e-6):
    diff = pred - true
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs(diff) / (np.abs(true) + eps)) * 100.0)
    smape = float(np.mean(2.0 * np.abs(diff) / (np.abs(pred) + np.abs(true) + eps)) * 100.0)
    return {"mae": mae, "mse": mse, "rmse": rmse, "mape(%)": mape, "smape(%)": smape}


def kmeans_np(x, n_clusters, n_iters=30, seed=42):
    n = x.shape[0]
    n_clusters = max(1, min(n_clusters, n))
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(n, size=n_clusters, replace=False)].copy()

    for _ in range(n_iters):
        dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for k in range(n_clusters):
            idx = np.where(labels == k)[0]
            if len(idx) > 0:
                new_centers[k] = x[idx].mean(axis=0)
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers
    dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    return centers, labels


def reshape_if_needed(generated):
    if generated.ndim == 3:
        return generated[:, None, :, :]
    if generated.ndim == 4:
        return generated
    raise ValueError(f"generated shape must be [N,L,C] or [N,K,L,C], got {generated.shape}")


def build_dates(dates_arr):
    if dates_arr is None:
        return None
    if dates_arr.ndim >= 2:
        return [str(dates_arr[i, 0])[:10] for i in range(dates_arr.shape[0])]
    return None


def main():
    args = parse_args()
    result_dir = args.result_dir
    save_dir = args.save_dir if args.save_dir else os.path.join(result_dir, "vis")
    ensure_dir(save_dir)

    generated = np.load(os.path.join(result_dir, args.generated_file))
    true = np.load(os.path.join(result_dir, args.true_file))
    generated = reshape_if_needed(generated)
    if true.ndim != 3:
        raise ValueError(f"true shape must be [N,L,C], got {true.shape}")
    if generated.shape[0] != true.shape[0] or generated.shape[2:] != true.shape[1:]:
        raise ValueError(f"shape mismatch generated={generated.shape}, true={true.shape}")

    dates_path = os.path.join(result_dir, args.dates_file)
    dates_arr = np.load(dates_path) if os.path.exists(dates_path) else None
    day_labels = build_dates(dates_arr)

    n, k, l, c = generated.shape
    feature_names = [x.strip() for x in args.feature_names.split(",") if x.strip()]
    if len(feature_names) != c:
        feature_names = [f"feature_{i}" for i in range(c)]

    errs = np.mean((generated - true[:, None, :, :]) ** 2, axis=(2, 3))
    best_k_idx = np.argmin(errs, axis=1)
    best_pred = generated[np.arange(n), best_k_idx, :, :]
    overall_best_metrics = compute_metrics(best_pred, true)

    all_generated = generated.reshape(n * k, l * c)
    scenario_centers_flat, _ = kmeans_np(all_generated, args.compress_n, n_iters=args.kmeans_iters, seed=args.seed)
    scenario_centers = scenario_centers_flat.reshape(-1, l, c)

    future_flat = true.reshape(n, l * c)
    future_centers_flat, _ = kmeans_np(future_flat, args.future_cluster_n, n_iters=args.kmeans_iters, seed=args.seed + 1)
    future_centers = future_centers_flat.reshape(-1, l, c)

    center_dist = np.linalg.norm(future_centers_flat[:, None, :] - scenario_centers_flat[None, :, :], axis=2)
    avg_center_dist = float(np.mean(np.min(center_dist, axis=1)))

    day_to_scenario_dist = np.linalg.norm(future_flat[:, None, :] - scenario_centers_flat[None, :, :], axis=2)
    day_best_dist = np.min(day_to_scenario_dist, axis=1)
    threshold = float(np.quantile(day_best_dist, 0.7))
    coverage_ratio = float(np.mean(day_best_dist <= threshold))

    report_path = os.path.join(save_dir, "scenario_eval_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== Best-of-K Metrics (generated vs true future days) ===\n")
        for k0, v in overall_best_metrics.items():
            f.write(f"{k0}: {v:.6f}\n")
        f.write("\n=== Compression/Coverage ===\n")
        f.write(f"generated_shape: {generated.shape}\n")
        f.write(f"compressed_scenarios_n: {scenario_centers.shape[0]}\n")
        f.write(f"future_clusters_n: {future_centers.shape[0]}\n")
        f.write(f"avg_min_dist(future_cluster_center -> generated_scenarios): {avg_center_dist:.6f}\n")
        f.write(f"coverage_threshold(70% quantile): {threshold:.6f}\n")
        f.write(f"coverage_ratio: {coverage_ratio:.6f}\n")

    scenario_plot_n = min(args.num_plot_scenarios, scenario_centers.shape[0])
    for s_idx in range(scenario_plot_n):
        d = np.linalg.norm(future_flat - scenario_centers_flat[s_idx][None, :], axis=1)
        top_idx = np.argsort(d)[: max(1, args.topk_days)]
        for feat_i, feat_name in enumerate(feature_names):
            fig, ax = plt.subplots(1, 1, figsize=(11, 4.2))
            x = np.arange(l)
            ax.plot(x, scenario_centers[s_idx, :, feat_i], label=f"Generated scenario #{s_idx}", linewidth=2.2)
            for rank, idx in enumerate(top_idx):
                label_date = day_labels[idx] if day_labels is not None else f"day_{idx}"
                ax.plot(x, true[idx, :, feat_i], label=f"Future {label_date} (rank {rank+1}, dist={d[idx]:.2f})", linewidth=1.3, alpha=0.85)
            ax.set_title(f"Scenario #{s_idx} vs most similar future days | {feat_name}")
            ax.set_xlabel("Step in day")
            ax.set_ylabel(feat_name)
            ax.grid(alpha=0.25)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(os.path.join(save_dir, f"s{s_idx}_{safe_name(feat_name)}_top.png"), dpi=170)
            plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(10, 5.6))
    im = ax.imshow(center_dist, aspect="auto")
    ax.set_title("Distance: future cluster centers vs generated compressed scenarios")
    ax.set_xlabel("Generated scenario index")
    ax.set_ylabel("Future cluster center index")
    fig.colorbar(im, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "center_dist.png"), dpi=170)
    plt.close(fig)

    np.save(os.path.join(save_dir, "compressed_scenarios.npy"), scenario_centers)
    np.save(os.path.join(save_dir, "future_centers.npy"), future_centers)

    print("Done.")
    print(f"result_dir: {result_dir}")
    print(f"save_dir: {save_dir}")
    print(f"report: {report_path}")
    print("best-of-K metrics:")
    for k0, v in overall_best_metrics.items():
        print(f"  {k0}: {v:.6f}")
    print(f"coverage_ratio: {coverage_ratio:.6f}")


if __name__ == "__main__":
    main()
