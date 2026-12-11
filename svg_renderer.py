import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from PIL import Image

import diffvg_torch


def compute_edge_saliency_and_colors(image_path, canvas_size=224):
    """
    读取参考图像，计算 Sobel 边缘显著性概率分布，用于 CLIPasso 风格的笔画位置初始化，
    并返回归一化后的目标图像张量 [3, H, W]。
    """
    img = Image.open(image_path).convert("RGB").resize(
        (canvas_size, canvas_size), Image.BICUBIC
    )
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]

    # 计算灰度图与 Sobel 梯度幅值作为显著性权重
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    edge = np.sqrt(gx ** 2 + gy ** 2)

    # 结合前景非白区域与边缘响应，构造采样概率分布
    non_white = 1.0 - np.min(arr, axis=2)
    saliency = edge * 3.0 + non_white * 0.5 + 1e-4
    prob = saliency.reshape(-1)
    prob = prob / prob.sum()

    target_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]
    return target_tensor, arr, prob


class SimpleSVGPainter(nn.Module):
    """
    彩色 CLIPasso 可微矢量渲染器（基于 diffvg_torch）：
    支持从参考图像显著性区域初始化贝塞尔控制点，并支持可学习的笔画 RGBA 颜色。
    """

    def __init__(
        self,
        num_paths=64,
        canvas_size=224,
        min_width=1.0,
        max_width=16.0,
        target_image_path=None,
        device=None,
    ):
        super().__init__()
        self.num_paths = num_paths
        self.canvas_size = canvas_size
        self.min_width = min_width
        self.max_width = max_width
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if target_image_path is not None:
            _, arr, prob = compute_edge_saliency_and_colors(
                target_image_path, canvas_size=canvas_size
            )
            init_points, init_rgb = self._init_from_saliency(
                num_paths, canvas_size, arr, prob
            )
        else:
            init_points = self._init_random_points(num_paths, canvas_size)
            init_rgb = np.random.uniform(0.1, 0.9, size=(num_paths, 3)).astype(
                np.float32
            )

        self.points = nn.Parameter(
            torch.tensor(init_points, dtype=torch.float32, device=self.device)
        )

        # 初始线宽约 2.5 px
        init_raw_w = torch.full(
            (num_paths,), 1.2, dtype=torch.float32, device=self.device
        )
        self.raw_widths = nn.Parameter(init_raw_w)

        # 将初始 RGB 颜色通过 logit 映射到可学习的 raw_colors
        init_rgb_clamped = np.clip(init_rgb, 0.05, 0.95)
        init_raw_rgb = np.log(init_rgb_clamped / (1.0 - init_rgb_clamped))
        init_raw_c = np.zeros((num_paths, 4), dtype=np.float32)
        init_raw_c[:, :3] = init_raw_rgb
        init_raw_c[:, 3] = 1.5  # sigmoid(1.5) ≈ 0.82
        self.raw_colors = nn.Parameter(
            torch.tensor(init_raw_c, dtype=torch.float32, device=self.device)
        )

    @staticmethod
    def _init_from_saliency(num_paths, canvas_size, arr, prob):
        indices = np.random.choice(canvas_size * canvas_size, size=num_paths, p=prob)
        ys = indices // canvas_size
        xs = indices % canvas_size

        radius = 0.08 * canvas_size
        paths = []
        colors = []
        for x, y in zip(xs, ys):
            p0 = np.array([float(x), float(y)], dtype=np.float32)
            p1 = p0 + np.random.uniform(-radius, radius, size=2).astype(np.float32)
            p2 = p1 + np.random.uniform(-radius, radius, size=2).astype(np.float32)
            p3 = p2 + np.random.uniform(-radius, radius, size=2).astype(np.float32)
            pts = np.clip(np.stack([p0, p1, p2, p3], axis=0), 0.0, canvas_size - 1.0)
            paths.append(pts)
            colors.append(arr[int(y), int(x), :])
        return np.stack(paths, axis=0), np.stack(colors, axis=0)

    @staticmethod
    def _init_random_points(num_paths, canvas_size):
        paths = []
        radius = 0.12 * canvas_size
        for _ in range(num_paths):
            p0 = np.array(
                [
                    random.uniform(0.15, 0.85) * canvas_size,
                    random.uniform(0.15, 0.85) * canvas_size,
                ],
                dtype=np.float32,
            )
            p1 = p0 + np.random.uniform(-radius, radius, size=2).astype(np.float32)
            p2 = p1 + np.random.uniform(-radius, radius, size=2).astype(np.float32)
            p3 = p2 + np.random.uniform(-radius, radius, size=2).astype(np.float32)
            pts = np.clip(np.stack([p0, p1, p2, p3], axis=0), 0.0, canvas_size - 1.0)
            paths.append(pts)
        return np.stack(paths, axis=0)

    def get_stroke_widths(self):
        return torch.clamp(
            F.softplus(self.raw_widths) + 0.5,
            min=self.min_width,
            max=self.max_width,
        )

    def get_stroke_colors(self):
        return torch.sigmoid(self.raw_colors)

    def clamp_parameters(self):
        with torch.no_grad():
            self.points.clamp_(0.0, float(self.canvas_size - 1))
            self.raw_widths.clamp_(-2.0, 5.0)
            self.raw_colors.clamp_(-4.5, 4.5)

    def clone_state(self):
        return {
            "points": self.points.detach().clone(),
            "raw_widths": self.raw_widths.detach().clone(),
            "raw_colors": self.raw_colors.detach().clone(),
        }

    def load_state(self, state):
        with torch.no_grad():
            self.points.copy_(state["points"])
            self.raw_widths.copy_(state["raw_widths"])
            self.raw_colors.copy_(state["raw_colors"])

    def render(self, seed=0, num_samples=2):
        widths = self.get_stroke_widths()
        colors = self.get_stroke_colors()

        shapes = []
        shape_groups = []
        num_ctrl = torch.tensor([2], dtype=torch.int32, device=self.device)

        for i in range(self.num_paths):
            path = diffvg_torch.Path(
                num_control_points=num_ctrl,
                points=self.points[i],
                stroke_width=widths[i],
                is_closed=False,
            )
            shapes.append(path)
            group = diffvg_torch.ShapeGroup(
                shape_ids=torch.tensor([i], dtype=torch.int32, device=self.device),
                fill_color=None,
                stroke_color=colors[i],
                use_even_odd_rule=True,
            )
            shape_groups.append(group)

        output = diffvg_torch.render(
            self.canvas_size,
            self.canvas_size,
            shapes,
            shape_groups,
            num_samples_x=num_samples,
            num_samples_y=num_samples,
            seed=seed,
        )
        output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
        rgb = output[:, :, :3]
        alpha = torch.clamp(output[:, :, 3:4], 0.0, 1.0)
        img = rgb * alpha + (1.0 - alpha)
        img = torch.clamp(img, 0.0, 1.0).permute(2, 0, 1)  # [3, H, W]
        return img

    @torch.no_grad()
    def save_png(self, img_tensor, filepath):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        vutils.save_image(img_tensor.detach().cpu(), str(filepath))

    @torch.no_grad()
    def save_svg(self, filepath):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        pts = self.points.detach().cpu().numpy()
        widths = self.get_stroke_widths().detach().cpu().numpy()
        colors = self.get_stroke_colors().detach().cpu().numpy()

        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.canvas_size}" '
            f'height="{self.canvas_size}" viewBox="0 0 {self.canvas_size} {self.canvas_size}">',
            f'  <rect width="100%" height="100%" fill="white"/>',
        ]
        for i in range(self.num_paths):
            p0, p1, p2, p3 = pts[i]
            r, g, b, a = colors[i]
            ri, gi, bi = int(r * 255), int(g * 255), int(b * 255)
            d = (
                f"M {p0[0]:.2f} {p0[1]:.2f} "
                f"C {p1[0]:.2f} {p1[1]:.2f}, {p2[0]:.2f} {p2[1]:.2f}, {p3[0]:.2f} {p3[1]:.2f}"
            )
            lines.append(
                f'  <path d="{d}" fill="none" stroke="rgb({ri},{gi},{bi})" '
                f'stroke-opacity="{a:.3f}" stroke-width="{widths[i]:.2f}" stroke-linecap="round"/>'
            )
        lines.append("</svg>")
        Path(filepath).write_text("\n".join(lines), encoding="utf-8")
