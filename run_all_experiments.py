import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from clipasso_color_loss import ColorCLIPassoLoss
from optimizers import optimize_bp, optimize_pso, optimize_sa
from svg_renderer import SimpleSVGPainter, compute_edge_saliency_and_colors


SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_target_images(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(
            f"未找到参考图片目录：{image_dir}，请将 3 张目标图片放入该目录中。"
        )
    files = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        raise RuntimeError(
            f"目录 {image_dir} 中没有任何图片文件（支持 .png/.jpg/.jpeg/.webp）。"
        )
    return [(p.stem, p) for p in files[:3]]


def save_loss_csv(history, filepath):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "iteration",
                "total_loss",
                "geom_loss",
                "sem_loss",
                "color_loss",
                "clip_score",
            ],
        )
        writer.writeheader()
        writer.writerows(history)


def make_plots(out_dir, targets, all_histories, num_iters):
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    n_imgs = len(targets)

    # 图 3-3: 参考原图 vs Color-CLIPasso (BP) 生成效果展示
    fig, axes = plt.subplots(2, n_imgs, figsize=(3.5 * n_imgs, 6.8), dpi=200)
    if n_imgs == 1:
        axes = np.expand_dims(axes, axis=1)
    for col, (slug, img_path) in enumerate(targets):
        tgt_img = Image.open(img_path).convert("RGB").resize((224, 224))
        res_img = Image.open(images_dir / f"{slug}_BP.png")
        axes[0, col].imshow(tgt_img)
        axes[0, col].set_title(f"Target: {slug}", fontsize=10)
        axes[0, col].axis("off")

        axes[1, col].imshow(res_img)
        axes[1, col].set_title(f"Color-CLIPasso (BP)", fontsize=10)
        axes[1, col].axis("off")
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_3_3_bp_results.png", bbox_inches="tight")
    plt.close(fig)

    # 图 3-4: 三种算法平均 Total Loss 对比曲线
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
    styles = {
        "BP": {"color": "#1f77b4", "linestyle": "-", "label": "Improved BP (AdamW)"},
        "PSO": {"color": "#ff7f0e", "linestyle": "--", "label": "PSO (Particle Swarm)"},
        "SA": {"color": "#2ca02c", "linestyle": "-.", "label": "SA (Simulated Annealing)"},
    }
    iters = np.arange(1, num_iters + 1)
    for algo in ["BP", "PSO", "SA"]:
        curves = np.array(
            [
                [row["total_loss"] for row in all_histories[(slug, algo)]]
                for slug, _ in targets
            ]
        )
        mean_curve = curves.mean(axis=0)
        ax.plot(iters, mean_curve, linewidth=2.0, **styles[algo])

    ax.set_title("Comparison of Total Loss Across Optimization Algorithms", fontsize=11)
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Total Loss", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_3_4_loss_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 图 3-5: 第一张目标图下三种算法效果对比 (Target vs PSO vs SA vs BP)
    first_slug, first_path = targets[0]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.5), dpi=200)
    axes[0].imshow(Image.open(first_path).convert("RGB").resize((224, 224)))
    axes[0].set_title("Target", fontsize=11)
    axes[0].axis("off")

    for ax, algo in zip(axes[1:], ["PSO", "SA", "BP"]):
        img = Image.open(images_dir / f"{first_slug}_{algo}.png")
        ax.imshow(img)
        ax.set_title(algo, fontsize=11)
        ax.axis("off")

    fig.suptitle(f"Algorithm Comparison on {first_slug}", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_3_5_algo_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Color-CLIPasso BP vs SA vs PSO Benchmark")
    parser.add_argument("--image-dir", type=str, default="./target_images")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--num-paths", type=int, default=64)
    parser.add_argument("--canvas-size", type=int, default=224)
    parser.add_argument("--geom-weight", type=float, default=1.0)
    parser.add_argument("--sem-weight", type=float, default=0.5)
    parser.add_argument("--color-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="./results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    targets = discover_target_images(args.image_dir)
    print(f"Loaded {len(targets)} target images: {[t[0] for t in targets]}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    all_histories = {}

    checkpoints = [200, 400, 600, 800, args.iters]
    checkpoints = sorted(set(c for c in checkpoints if c <= args.iters))

    for slug, img_path in targets:
        print(f"\n==================== Image: {slug} ({img_path.name}) ====================")
        set_seed(args.seed)
        target_tensor, _, _ = compute_edge_saliency_and_colors(
            img_path, canvas_size=args.canvas_size
        )
        painter = SimpleSVGPainter(
            num_paths=args.num_paths,
            canvas_size=args.canvas_size,
            target_image_path=img_path,
            device=device,
        )
        init_state = painter.clone_state()
        loss_fn = ColorCLIPassoLoss(
            target_image=target_tensor,
            device=device,
            geom_weight=args.geom_weight,
            sem_weight=args.sem_weight,
            color_weight=args.color_weight,
        )

        for algo_name, runner in [
            ("BP", lambda: optimize_bp(painter, loss_fn, init_state, num_iters=args.iters)),
            ("SA", lambda: optimize_sa(painter, loss_fn, init_state, num_iters=args.iters)),
            ("PSO", lambda: optimize_pso(painter, loss_fn, init_state, num_iters=args.iters)),
        ]:
            print(f"\n--- Running {algo_name} ---")
            set_seed(args.seed)
            history, best_state, best_loss, runtime, peak_mem = runner()
            all_histories[(slug, algo_name)] = history

            painter.load_state(best_state)
            with torch.no_grad():
                best_img = painter.render(seed=0, num_samples=2)
                final_clip_score = loss_fn.compute_clip_score(best_img)

            png_path = out_dir / "images" / f"{slug}_{algo_name}.png"
            svg_path = out_dir / "images" / f"{slug}_{algo_name}.svg"
            painter.save_png(best_img, png_path)
            painter.save_svg(svg_path)
            svg_kb = svg_path.stat().st_size / 1024.0

            save_loss_csv(
                history, out_dir / "loss_curves" / f"{slug}_{algo_name}.csv"
            )

            row = {
                "image_name": slug,
                "algorithm": algo_name,
                "best_total_loss": round(best_loss, 4),
                "final_clip_score": round(final_clip_score, 4),
                "runtime_sec": round(runtime, 2),
                "peak_gpu_mem_mb": round(peak_mem, 1),
                "svg_size_kb": round(svg_kb, 2),
            }
            for cp in checkpoints:
                row[f"loss_iter_{cp}"] = round(history[cp - 1]["total_loss"], 4)
                row[f"geom_loss_iter_{cp}"] = round(history[cp - 1]["geom_loss"], 4)
                row[f"sem_loss_iter_{cp}"] = round(history[cp - 1]["sem_loss"], 4)
                row[f"color_loss_iter_{cp}"] = round(history[cp - 1]["color_loss"], 4)
            summary_rows.append(row)

    summary_path = out_dir / "metrics_summary.csv"
    fieldnames = list(summary_rows[0].keys())
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    make_plots(out_dir, targets, all_histories, args.iters)

    print("\n==================== Summary ====================")
    for r in summary_rows:
        print(
            f"{r['image_name']:12s} | {r['algorithm']:3s} | "
            f"BestLoss={r['best_total_loss']:.4f} | CLIPScore={r['final_clip_score']:.4f} | "
            f"Time={r['runtime_sec']:.1f}s | PeakMem={r['peak_gpu_mem_mb']:.1f}MB | SVG={r['svg_size_kb']:.1f}KB"
        )
    print(f"\nAll results saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
