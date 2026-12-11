import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

import clip


class ColorCLIPassoLoss(nn.Module):
    """
    彩色 CLIPasso 联合损失（无需文本提示词，纯图像引导）：
    1. CLIP 几何结构损失（ViT-B/32 中间层特征 L2 距离）
    2. CLIP 语义对齐损失（CLIP 图像编码器深层余弦距离）
    3. 多尺度色彩感知损失（引导可学习笔画颜色还原目标图像色彩）
    """

    def __init__(
        self,
        target_image,
        device,
        geom_weight=1.0,
        sem_weight=0.5,
        color_weight=1.5,
        num_views=4,
    ):
        super().__init__()
        self.device = device
        self.geom_weight = geom_weight
        self.sem_weight = sem_weight
        self.color_weight = color_weight
        self.num_views = num_views

        # 加载并冻结 CLIP (ViT-B/32)，jit=False 兼容 PyTorch 1.x/2.x
        self.clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
        self.clip_model.float().eval()
        for p in self.clip_model.parameters():
            p.requires_grad_(False)

        # 注册中间层特征钩子，提取浅层/中层几何结构特征
        self._hook_feats = {}
        self.clip_model.visual.transformer.resblocks[3].register_forward_hook(
            self._make_hook("block3")
        )
        self.clip_model.visual.transformer.resblocks[7].register_forward_hook(
            self._make_hook("block7")
        )

        self.register_buffer(
            "clip_mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(
                1, 3, 1, 1
            ),
        )
        self.register_buffer(
            "clip_std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(
                1, 3, 1, 1
            ),
        )

        # 缓存目标图像 [1, 3, H, W]
        if target_image.dim() == 3:
            target_image = target_image.unsqueeze(0)
        self.register_buffer("target_image", target_image.to(device))

        with torch.no_grad():
            tgt_emb, tgt_mid = self._encode_clip_with_mid(self.target_image)
        self.register_buffer("target_emb", F.normalize(tgt_emb, dim=-1).detach())
        self.register_buffer("target_b3", tgt_mid["block3"].detach())
        self.register_buffer("target_b7", tgt_mid["block7"].detach())

        self.augment = T.Compose(
            [
                T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                T.RandomPerspective(distortion_scale=0.15, p=0.4),
            ]
        )

    def _make_hook(self, name):
        def fn(module, inp, out):
            # ViT resblock 输出形状为 [L, B, C] -> 转为 [B, L, C]
            self._hook_feats[name] = out.permute(1, 0, 2)

        return fn

    def _encode_clip_with_mid(self, images):
        imgs = F.interpolate(
            images, size=(224, 224), mode="bilinear", align_corners=False
        )
        imgs = (imgs - self.clip_mean) / self.clip_std
        self._hook_feats = {}
        emb = self.clip_model.encode_image(imgs)
        return emb, dict(self._hook_feats)

    def forward(self, rendered_image):
        """
        rendered_image: [3, H, W]，取值范围 [0, 1]
        返回: total_loss, geom_loss_val, sem_loss_val, color_loss_val, clip_score
        """
        if rendered_image.dim() == 3:
            img = rendered_image.unsqueeze(0)
        else:
            img = rendered_image

        # 同步增强渲染图与目标图，保持几何对齐
        ren_views = []
        tgt_views = []
        pair = torch.cat([img, self.target_image], dim=0)  # [2, 3, H, W]
        for _ in range(self.num_views):
            aug_pair = self.augment(pair)
            ren_views.append(aug_pair[0])
            tgt_views.append(aug_pair[1])
        ren_batch = torch.stack(ren_views, dim=0)
        tgt_batch = torch.stack(tgt_views, dim=0)

        ren_emb, ren_mid = self._encode_clip_with_mid(ren_batch)
        with torch.no_grad():
            tgt_emb, tgt_mid = self._encode_clip_with_mid(tgt_batch)

        # 1. CLIP 几何结构损失（中间层特征 L2 距离）
        geom_loss = 0.5 * (
            F.mse_loss(
                F.normalize(ren_mid["block3"], dim=-1),
                F.normalize(tgt_mid["block3"], dim=-1),
            )
            + F.mse_loss(
                F.normalize(ren_mid["block7"], dim=-1),
                F.normalize(tgt_mid["block7"], dim=-1),
            )
        )

        # 2. CLIP 语义对齐损失（深层余弦距离）
        ren_norm = F.normalize(ren_emb, dim=-1)
        tgt_norm = F.normalize(tgt_emb, dim=-1)
        sem_sim = (ren_norm * tgt_norm).sum(dim=-1).mean()
        sem_loss = 1.0 - sem_sim

        # 3. 多尺度色彩对齐损失（彩色 CLIPasso 扩展）
        r_32 = F.interpolate(img, size=(32, 32), mode="area")
        t_32 = F.interpolate(self.target_image, size=(32, 32), mode="area")
        r_112 = F.interpolate(img, size=(112, 112), mode="bilinear", align_corners=False)
        t_112 = F.interpolate(
            self.target_image, size=(112, 112), mode="bilinear", align_corners=False
        )
        color_loss = 0.6 * F.mse_loss(r_32, t_32) + 0.4 * F.mse_loss(r_112, t_112)

        total_loss = (
            self.geom_weight * geom_loss
            + self.sem_weight * sem_loss
            + self.color_weight * color_loss
        )
        return (
            total_loss,
            float(geom_loss.detach().item()),
            float(sem_loss.detach().item()),
            float(color_loss.detach().item()),
            float(sem_sim.detach().item()),
        )

    @torch.no_grad()
    def compute_clip_score(self, rendered_image):
        """无增强下的图像级 CLIPScore（渲染图与参考图在 CLIP 空间的余弦相似度）。"""
        if rendered_image.dim() == 3:
            img = rendered_image.unsqueeze(0)
        else:
            img = rendered_image
        emb, _ = self._encode_clip_with_mid(img)
        emb = F.normalize(emb, dim=-1)
        score = (emb * self.target_emb).sum(dim=-1).mean()
        return float(score.item())
