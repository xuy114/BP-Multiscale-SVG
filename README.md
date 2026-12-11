# 彩色 CLIPasso 矢量图形生成课程实验代码（BP vs SA vs PSO）

## 1. 准备 3 张参考图片
本实验**不需要任何文本提示词**（纯图像引导），只需将你准备好的 3 张参考图片（支持 `.png` / `.jpg` / `.jpeg` / `.webp`，建议主体清晰、背景简洁）放入：
`AlgorithmDesign/target_images/`

## 2. 目录结构
- `target_images/`: 放置 3 张目标参考图像
- `svg_renderer.py`: 彩色 CLIPasso 可微矢量渲染器（基于 `diffvg_torch`，支持边缘显著性笔画初始化与初始颜色采样）
- `clipasso_color_loss.py`: 彩色 CLIPasso 联合损失（CLIP 中间层几何损失 + CLIP 语义损失 + 多尺度色彩损失）
- `optimizers.py`: 改进 BP（分组 AdamW + 余弦退火 + 梯度裁剪）、模拟退火（SA）、粒子群优化（PSO）
- `run_all_experiments.py`: 一键运行全部 3 张图 × 3 种算法的对比实验并生成图表

## 3. 服务器运行方法
```bash
cd AlgorithmDesign
OMP_NUM_THREADS=4 python run_all_experiments.py --iters 1000 --num-paths 64
```
> 仅依赖已本地缓存的 `CLIP ViT-B/32`，无需联网拉取 DINOv2。

## 4. 实验输出文件
运行完成后会在 `results/` 下生成：
- `results/metrics_summary.csv`（汇总表：200/400/600/800/1000 步 Loss、CLIPScore、耗时、峰值显存、SVG 大小）
- `results/plots/fig_3_3_bp_results.png`（3 张参考图 vs 彩色 CLIPasso BP 生成图）
- `results/plots/fig_3_4_loss_comparison.png`（BP vs SA vs PSO 损失曲线对比图）
- `results/plots/fig_3_5_algo_comparison.png`（Target vs PSO vs SA vs BP 生成效果对比图）
- `results/images/*.png` 与 `*.svg`（各实验独立输出）
