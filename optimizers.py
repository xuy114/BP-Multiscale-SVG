import math
import random
import time

import torch


def _reset_memory_stats(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)


def _get_peak_memory_mb(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return 0.0


def optimize_bp(
    painter,
    loss_fn,
    init_state,
    num_iters=1000,
    point_lr=1.0,
    width_lr=0.1,
    color_lr=0.05,
    weight_decay=1e-4,
    max_grad_norm=1.0,
):
    """
    改进 BP 算法：分组 AdamW 优化器 + 余弦退火学习率调度 + 梯度裁剪
    """
    painter.load_state(init_state)
    device = painter.device
    _reset_memory_stats(device)
    t0 = time.perf_counter()

    optimizer = torch.optim.AdamW(
        [
            {"params": [painter.points], "lr": point_lr},
            {"params": [painter.raw_widths], "lr": width_lr},
            {"params": [painter.raw_colors], "lr": color_lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_iters, eta_min=1e-3
    )

    best_loss = float("inf")
    best_state = painter.clone_state()
    history = []

    for it in range(1, num_iters + 1):
        optimizer.zero_grad()
        img = painter.render(seed=it, num_samples=2)
        total_loss, geom_l, sem_l, color_l, _ = loss_fn(img)
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [painter.points, painter.raw_widths, painter.raw_colors],
            max_norm=max_grad_norm,
        )
        optimizer.step()
        scheduler.step()
        painter.clamp_parameters()

        val = float(total_loss.detach().item())
        if val < best_loss:
            best_loss = val
            best_state = painter.clone_state()

        # 每 20 步或关键节点计算一次纯净 CLIPScore，节省评估开销
        if it % 20 == 0 or it == 1 or it == num_iters:
            clip_score = loss_fn.compute_clip_score(img.detach())
        else:
            clip_score = history[-1]["clip_score"]

        history.append(
            {
                "iteration": it,
                "total_loss": val,
                "geom_loss": geom_l,
                "sem_loss": sem_l,
                "color_loss": color_l,
                "clip_score": clip_score,
            }
        )

        if it % 100 == 0 or it == 1:
            print(
                f"  [BP]  iter {it:04d}/{num_iters} | loss={val:.4f} "
                f"(geom={geom_l:.4f}, sem={sem_l:.4f}, color={color_l:.4f}) | CLIPScore={clip_score:.4f}"
            )

    runtime = time.perf_counter() - t0
    peak_mem = _get_peak_memory_mb(device)
    return history, best_state, best_loss, runtime, peak_mem


@torch.no_grad()
def optimize_sa(
    painter,
    loss_fn,
    init_state,
    num_iters=1000,
    init_temp=0.05,
    cooling_rate=0.995,
    min_temp=1e-4,
):
    """
    模拟退火算法（Simulated Annealing, SA）：无梯度随机扰动搜索
    """
    painter.load_state(init_state)
    device = painter.device
    _reset_memory_stats(device)
    t0 = time.perf_counter()

    cur_img = painter.render(seed=0, num_samples=2)
    cur_loss_t, cur_geom_l, cur_sem_l, cur_color_l, _ = loss_fn(cur_img)
    cur_loss = float(cur_loss_t.item())

    best_loss = cur_loss
    best_state = painter.clone_state()
    temp = init_temp
    history = []

    for it in range(1, num_iters + 1):
        prev_state = painter.clone_state()

        scale = max(temp / init_temp, 0.05)
        painter.points.add_(torch.randn_like(painter.points) * (3.0 * scale))
        painter.raw_widths.add_(torch.randn_like(painter.raw_widths) * (0.15 * scale))
        painter.raw_colors.add_(torch.randn_like(painter.raw_colors) * (0.15 * scale))
        painter.clamp_parameters()

        img = painter.render(seed=it, num_samples=2)
        new_loss_t, new_geom_l, new_sem_l, new_color_l, _ = loss_fn(img)
        new_loss = float(new_loss_t.item())

        delta = new_loss - cur_loss
        if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-8)):
            cur_loss = new_loss
            cur_geom_l = new_geom_l
            cur_sem_l = new_sem_l
            cur_color_l = new_color_l
            cur_img = img
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_state = painter.clone_state()
        else:
            painter.load_state(prev_state)

        temp = max(temp * cooling_rate, min_temp)
        if it % 20 == 0 or it == 1 or it == num_iters:
            clip_score = loss_fn.compute_clip_score(cur_img)
        else:
            clip_score = history[-1]["clip_score"]

        history.append(
            {
                "iteration": it,
                "total_loss": cur_loss,
                "geom_loss": cur_geom_l,
                "sem_loss": cur_sem_l,
                "color_loss": cur_color_l,
                "clip_score": clip_score,
            }
        )

        if it % 100 == 0 or it == 1:
            print(
                f"  [SA]  iter {it:04d}/{num_iters} | loss={cur_loss:.4f} | best={best_loss:.4f} | CLIPScore={clip_score:.4f}"
            )

    runtime = time.perf_counter() - t0
    peak_mem = _get_peak_memory_mb(device)
    return history, best_state, best_loss, runtime, peak_mem


@torch.no_grad()
def optimize_pso(
    painter,
    loss_fn,
    init_state,
    num_iters=1000,
    swarm_size=4,
    w=0.7,
    c1=1.4,
    c2=1.4,
):
    """
    粒子群优化算法（Particle Swarm Optimization, PSO）：无梯度群体协同搜索
    """
    device = painter.device
    _reset_memory_stats(device)
    t0 = time.perf_counter()

    keys = ["points", "raw_widths", "raw_colors"]
    particles = []
    velocities = []
    p_best_states = []
    p_best_losses = []

    for s in range(swarm_size):
        state = {k: init_state[k].clone() for k in keys}
        if s > 0:
            state["points"].add_(torch.randn_like(state["points"]) * 6.0)
            state["raw_widths"].add_(torch.randn_like(state["raw_widths"]) * 0.25)
            state["raw_colors"].add_(torch.randn_like(state["raw_colors"]) * 0.25)
        painter.load_state(state)
        painter.clamp_parameters()
        state = painter.clone_state()

        vel = {k: torch.zeros_like(state[k]) for k in keys}
        img = painter.render(seed=s, num_samples=2)
        loss_t, _, _, _, _ = loss_fn(img)
        loss_v = float(loss_t.item())

        particles.append(state)
        velocities.append(vel)
        p_best_states.append({k: state[k].clone() for k in keys})
        p_best_losses.append(loss_v)

    g_idx = min(range(swarm_size), key=lambda idx: p_best_losses[idx])
    g_best_loss = p_best_losses[g_idx]
    g_best_state = {k: p_best_states[g_idx][k].clone() for k in keys}
    history = []

    best_geom_l, best_sem_l, best_color_l = 0.0, 0.0, 0.0

    for it in range(1, num_iters + 1):
        for s in range(swarm_size):
            for k in keys:
                r1 = torch.rand_like(particles[s][k])
                r2 = torch.rand_like(particles[s][k])
                velocities[s][k] = (
                    w * velocities[s][k]
                    + c1 * r1 * (p_best_states[s][k] - particles[s][k])
                    + c2 * r2 * (g_best_state[k] - particles[s][k])
                )
                particles[s][k].add_(velocities[s][k])

            painter.load_state(particles[s])
            painter.clamp_parameters()
            particles[s] = painter.clone_state()

            img = painter.render(seed=it, num_samples=2)
            loss_t, geom_l, sem_l, color_l, _ = loss_fn(img)
            loss_v = float(loss_t.item())

            if loss_v < p_best_losses[s]:
                p_best_losses[s] = loss_v
                p_best_states[s] = {k: particles[s][k].clone() for k in keys}

            if loss_v < g_best_loss:
                g_best_loss = loss_v
                g_best_state = {k: particles[s][k].clone() for k in keys}
                best_geom_l, best_sem_l, best_color_l = geom_l, sem_l, color_l

        if it % 20 == 0 or it == 1 or it == num_iters:
            painter.load_state(g_best_state)
            best_img = painter.render(seed=it, num_samples=2)
            if best_geom_l == 0.0 and best_sem_l == 0.0:
                _, best_geom_l, best_sem_l, best_color_l, _ = loss_fn(best_img)
            clip_score = loss_fn.compute_clip_score(best_img)
        else:
            clip_score = history[-1]["clip_score"]

        history.append(
            {
                "iteration": it,
                "total_loss": g_best_loss,
                "geom_loss": best_geom_l,
                "sem_loss": best_sem_l,
                "color_loss": best_color_l,
                "clip_score": clip_score,
            }
        )

        if it % 100 == 0 or it == 1:
            print(
                f"  [PSO] iter {it:04d}/{num_iters} | g_best_loss={g_best_loss:.4f} | CLIPScore={clip_score:.4f}"
            )

    runtime = time.perf_counter() - t0
    peak_mem = _get_peak_memory_mb(device)
    return history, g_best_state, g_best_loss, runtime, peak_mem
