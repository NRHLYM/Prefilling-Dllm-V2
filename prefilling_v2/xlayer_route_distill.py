"""Deep-to-shallow route distillation.

Supports three modes:
  - "last" (default): teacher route layer (e.g. 27) distills all earlier route layers.
  - "last_dense": teacher is a full-dense layer (e.g. 27); its exact dense attention
    chunk mass top-k distills all earlier sparse route layers.
  - "chain": each sparse route layer aligns to the next sparse route layer
    (e.g. 3->7, 7->11, 11->15, 15->19, 19->23, 23->27), with each target detached.
"""

from __future__ import annotations

import math

import torch


def route_priorities(
    route_q: torch.Tensor,
    landmark_keys: torch.Tensor,
    prior_bias: torch.Tensor,
    local_lse: torch.Tensor,
    dropped: torch.Tensor,
    query_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-KV-head chunk priorities [rows, kv_heads, chunks] and remote mask."""

    batch, length, query_heads, dim = route_q.shape
    chunks, kv_heads, groups = landmark_keys.shape[1:4]
    if query_heads != kv_heads * groups:
        raise ValueError("query heads do not match grouped landmark heads")
    if dropped.shape != (batch, length, chunks):
        raise ValueError("drop mask does not match route layout")
    if query_mask.shape != (batch, length):
        raise ValueError("query mask does not match route layout")
    rows, positions = torch.where(query_mask.bool())
    grouped_q = route_q.float().reshape(batch, length, kv_heads, groups, dim)
    logits = torch.einsum(
        "rhgd,rchgd->rhgc",
        grouped_q[rows, positions],
        landmark_keys.detach().float()[rows],
    ) * (1.0 / math.sqrt(dim))
    logits = logits + prior_bias.detach().float().permute(0, 2, 3, 1)[rows]
    remote_lse = torch.logsumexp(logits, dim=-1)
    total_lse = torch.logaddexp(
        local_lse.detach().float()[rows, positions], remote_lse
    )
    priorities = (logits - total_lse.unsqueeze(-1)).amax(dim=2)
    remote = ~dropped[rows, positions].bool()
    return priorities, remote


def record_route_priorities(
    layer: torch.nn.Module,
    route_q: torch.Tensor,
    landmark_keys: torch.Tensor,
    prior_bias: torch.Tensor,
    local_lse: torch.Tensor,
    dropped: torch.Tensor,
) -> None:
    priorities, remote = route_priorities(
        route_q,
        landmark_keys,
        prior_bias,
        local_lse,
        dropped,
        layer.xlayer_query_mask,
    )
    if bool(getattr(layer, "xlayer_is_teacher", False)) and not bool(getattr(layer, "xlayer_self_dense", False)):
        priorities = priorities.detach()
    layer.xlayer_priorities = priorities
    layer.xlayer_remote = remote


@torch.no_grad()
def record_dense_teacher_priorities(
    layer: torch.nn.Module,
    query_blhd: torch.Tensor,
    key_blhd: torch.Tensor,
    attention_mask: torch.Tensor | None,
    chunk_size: int,
    local_window: int,
    filter_sink_heads: bool = False,
    mean_all_heads: bool = False,
    attr_name: str = "xlayer_priorities",
) -> None:
    """Record detached chunk-level dense attention mass priorities [rows, kv_heads, chunks]."""
    from prefilling_v2.kernel_utils import remote_drop_mask

    query_mask = layer.xlayer_query_mask
    batch, length, query_heads, dim = query_blhd.shape
    kv_heads = key_blhd.shape[2]
    groups = query_heads // kv_heads
    chunks = length // int(chunk_size)

    if attention_mask is None:
        key_valid = torch.ones((batch, length), dtype=torch.bool, device=key_blhd.device)
    elif attention_mask.ndim == 2 and attention_mask.shape[-1] == length:
        key_valid = attention_mask.to(device=key_blhd.device, dtype=torch.bool)
    elif attention_mask.ndim == 4 and attention_mask.shape[-1] == length:
        flat = attention_mask.reshape(attention_mask.shape[0], -1, length)
        if flat.dtype == torch.bool:
            key_valid = flat.any(dim=1)
        else:
            key_valid = torch.isfinite(flat).any(dim=1) & (flat > -1.0e8).any(dim=1)
        key_valid = key_valid.to(device=key_blhd.device)
    else:
        raise ValueError(f"unsupported attention_mask shape {tuple(attention_mask.shape)}")

    rows, positions = torch.where(query_mask.bool())
    dropped = remote_drop_mask(key_valid, int(local_window), int(chunk_size))
    remote = ~dropped[rows, positions].bool()
    if rows.numel() == 0:
        layer.xlayer_priorities = torch.empty(
            (0, kv_heads, chunks), dtype=torch.float32, device=key_blhd.device
        )
        layer.xlayer_remote = remote
        return

    # Exclude landmark slots (last slot of each chunk) when summing content token attention mass
    pos_idx = torch.arange(length, device=key_blhd.device)
    is_content = (pos_idx % int(chunk_size)) != (int(chunk_size) - 1)
    content_valid = key_valid & is_content.unsqueeze(0)

    q_sel = query_blhd.detach().float().reshape(batch, length, kv_heads, groups, dim)[rows, positions]
    k_all = key_blhd.detach().float()[rows]  # [R, L, Hkv, D]
    scale = 1.0 / math.sqrt(float(dim))
    logits = (torch.einsum("rhgd,rlhd->rhgl", q_sel, k_all).float()) * scale
    k_mask = content_valid[rows][:, None, None, :]  # [R, 1, 1, L]
    logits = logits.masked_fill(~k_mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    probs = probs * k_mask.float()
    # Sum token attention mass inside each 64-token chunk -> [R, Hkv, G, C]
    chunk_mass = probs.reshape(rows.numel(), kv_heads, groups, chunks, int(chunk_size)).sum(dim=-1)
    if filter_sink_heads:
        # Dynamically rank all Hq heads by boundary sink mass (chunk 0 + chunk 1 + last valid chunk)
        # and keep the bottom 50% lowest-sink (retrieval) heads, then average their chunk probabilities.
        flat_cm = chunk_mass.reshape(rows.numel(), query_heads, chunks)
        last_c = (key_valid[rows].sum(dim=-1).clamp_min(1) - 1) // int(chunk_size)  # [R]
        r_idx = torch.arange(rows.numel(), device=key_blhd.device)
        last_m = flat_cm[r_idx, :, last_c]  # [R, Hq]
        c1_idx = min(1, chunks - 1)
        bd_mass = (flat_cm[:, :, 0] + flat_cm[:, :, c1_idx] + last_m).mean(dim=0)  # [Hq]
        keep_n = max(1, query_heads // 2)
        keep_heads = bd_mass.argsort()[:keep_n]
        # Broadcast mean non-sink log-prob across kv_heads dim [R, 1, C] -> [R, Hkv, C]
        mean_mass = flat_cm[:, keep_heads, :].mean(dim=1, keepdim=True).expand(rows.numel(), kv_heads, chunks)
        priorities = mean_mass.clamp_min(1.0e-12).log()
    elif mean_all_heads:
        # Mean over all Hq=28 heads directly (no amax hijack, preserves all retrieval heads)
        mean_mass = chunk_mass.mean(dim=(1, 2), keepdim=False).unsqueeze(1).expand(rows.numel(), kv_heads, chunks)
        priorities = mean_mass.clamp_min(1.0e-12).log()
    else:
        # Match route_priorities aggregation: log chunk mass, max over GQA group -> [R, Hkv, C]
        priorities = chunk_mass.clamp_min(1.0e-12).log().amax(dim=2)
    setattr(layer, attr_name, priorities.detach())
    layer.xlayer_remote = remote.detach()


def xlayer_distill_loss(
    teacher_priorities: torch.Tensor,
    student_priorities: list[torch.Tensor],
    remote: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    sentinel = torch.finfo(torch.float32).min
    usable = remote.any(-1)
    if not student_priorities:
        raise RuntimeError("cross-layer distillation has no student layers")
    if not bool(usable.any()):
        loss = sum(student.sum() for student in student_priorities) * 0.0
        return loss, {"xlayer_rows": 0.0, "xlayer_teacher_overlap": 0.0}
    remote = remote[usable]
    teacher = teacher_priorities[usable].float()
    teacher_prob = (
        teacher.masked_fill(~remote[:, None, :], sentinel).softmax(-1).mean(1)
    )
    k = max(1, min(int(topk), int(remote.sum(-1).min().item())))
    top = teacher_prob.masked_fill(~remote, -1.0).topk(k, dim=-1).indices
    target = torch.zeros_like(teacher_prob).scatter_(-1, top, 1.0)
    target = target * remote.float()
    target = target / target.sum(-1, keepdim=True).clamp_min(1.0)
    losses = []
    overlaps = []
    for student in student_priorities:
        student = student[usable].float()
        log_probs = student.masked_fill(~remote[:, None, :], sentinel).log_softmax(-1)
        losses.append(-(log_probs * target[:, None, :]).sum(-1).mean())
        with torch.no_grad():
            student_prob = log_probs.exp().mean(1)
            student_top = student_prob.masked_fill(~remote, -1.0).topk(k, dim=-1).indices
            picked = torch.zeros_like(student_prob).scatter_(-1, student_top, 1.0)
            overlaps.append(float(((picked * (target > 0)).sum(-1) / k).mean()))
    loss = torch.stack(losses).mean()
    return loss, {
        "xlayer_rows": float(usable.sum().item()),
        "xlayer_teacher_overlap": sum(overlaps) / len(overlaps),
    }


def subsample_query_mask(selected: torch.Tensor, max_per_row: int, seed: int) -> torch.Tensor:
    mask = torch.zeros_like(selected, dtype=torch.bool)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    for row in range(selected.shape[0]):
        positions = torch.nonzero(selected[row].reshape(-1), as_tuple=True)[0]
        if positions.numel() == 0:
            continue
        if positions.numel() > max_per_row:
            keep = torch.randperm(positions.numel(), generator=generator)[:max_per_row]
            positions = positions[keep.to(positions.device)]
        mask[row].view(-1)[positions] = True
    return mask


def prepare_xlayer_distill(
    model: torch.nn.Module,
    query_mask: torch.Tensor,
    teacher_layer: int,
    *,
    mode: str = "last",
    chunk_size: int = 64,
    local_window: int = 256,
    teacher_model: torch.nn.Module | None = None,
):
    from prefilling_v2.attention import KernelDreamFullRouteAttention

    if mode not in {"last", "last_dense", "last_dense_nosink", "last_dense_nosink_softkl", "last_dense_mean_softkl", "chain", "hidden", "soft_kl", "soft_kl_besthead", "soft_kl_replace_sink_kv", "soft_kl_rkl", "soft_kl_symkl", "self_dense_soft_kl", "parallel_dense_soft_kl"}:
        raise ValueError(f"unsupported route_xlayer_mode={mode}")
    layers = model.model.layers if hasattr(model, "model") else None
    if layers is None:
        raise TypeError("expected a DreamModel-like object with model.layers")

    # Clear stale attributes across all layers
    for layer in layers:
        attn = layer.self_attn
        attn.xlayer_query_mask = None
        attn.xlayer_is_teacher = False
        attn.xlayer_priorities = None
        attn.xlayer_remote = None
        attn.xlayer_self_dense = False
        attn.xlayer_dense_priorities = None

    route = [
        (index, layer.self_attn)
        for index, layer in enumerate(layers)
        if isinstance(layer.self_attn, KernelDreamFullRouteAttention)
    ]
    indices = [index for index, _ in route]

    if mode == "hidden":
        if teacher_layer < 0 or teacher_layer >= len(layers):
            raise ValueError(f"teacher layer {teacher_layer} out of range")
        teacher_mod = layers[teacher_layer]
        student_mods = [layers[idx] for idx, _ in route if idx < teacher_layer]
        if not student_mods:
            raise ValueError("no route layers before the hidden-state teacher layer")
        handles = []

        def _make_hook(mod, is_teacher: bool):
            def _hook(_module, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                mod._xlayer_hidden = h
            return _hook

        for mod in student_mods:
            mod._xlayer_hidden = None
            handles.append(mod.register_forward_hook(_make_hook(mod, False)))
        teacher_mod._xlayer_hidden = None
        handles.append(teacher_mod.register_forward_hook(_make_hook(teacher_mod, True)))
        teacher_mod._xlayer_handles = handles
        teacher_mod._xlayer_hidden_qmask = query_mask
        return teacher_mod, student_mods

    if mode == "parallel_dense_soft_kl":
        if teacher_model is None:
            raise ValueError("parallel_dense_soft_kl requires a loaded teacher_model")
        t_core = teacher_model.get_base_model() if hasattr(teacher_model, "get_base_model") else teacher_model
        t_layers = t_core.model.layers if hasattr(t_core, "model") else t_core.layers
        for tl in t_layers:
            tl.self_attn.xlayer_query_mask = None
            tl.self_attn.xlayer_priorities = None
            tl.self_attn.xlayer_remote = None
        t_attns = []
        s_attns = []
        for index, s_attn in route:
            t_attn = t_layers[index].self_attn
            t_attn.xlayer_query_mask = query_mask
            t_attn.xlayer_is_teacher = True
            t_attn.xlayer_chunk_size = int(chunk_size)
            t_attn.xlayer_local_window = int(local_window)
            t_attn.xlayer_filter_sink = True
            t_attn.xlayer_mean_all = False
            s_attn.xlayer_query_mask = query_mask
            s_attn.xlayer_is_teacher = False
            t_attns.append(t_attn)
            s_attns.append(s_attn)
        return t_attns, s_attns

    if mode in {"last_dense", "last_dense_nosink", "last_dense_nosink_softkl", "last_dense_mean_softkl"}:
        if teacher_layer < 0 or teacher_layer >= len(layers):
            raise ValueError(f"teacher layer {teacher_layer} out of range")
        teacher = layers[teacher_layer].self_attn
        if isinstance(teacher, KernelDreamFullRouteAttention):
            raise ValueError(f"mode=last_dense requires layer {teacher_layer} to be dense, not route")
        teacher.xlayer_query_mask = query_mask
        teacher.xlayer_is_teacher = True
        teacher.xlayer_chunk_size = int(chunk_size)
        teacher.xlayer_local_window = int(local_window)
        teacher.xlayer_filter_sink = mode in {"last_dense_nosink", "last_dense_nosink_softkl"}
        teacher.xlayer_mean_all = mode == "last_dense_mean_softkl" 
        students = []
        for index, attn in route:
            if index < teacher_layer:
                attn.xlayer_query_mask = query_mask
                attn.xlayer_is_teacher = False
                students.append(attn)
        if not students:
            raise ValueError("no route layers before the dense teacher layer")
        return teacher, students

    if teacher_layer not in indices:
        raise ValueError(f"teacher layer {teacher_layer} is not a route layer: {indices}")
    teacher = None
    students = []
    for index, attn in route:
        attn.xlayer_query_mask = query_mask
        attn.xlayer_is_teacher = index == teacher_layer
        if index == teacher_layer:
            teacher = attn
            if mode == "self_dense_soft_kl":
                attn.xlayer_self_dense = True
                attn.xlayer_chunk_size = int(chunk_size)
                attn.xlayer_local_window = int(local_window)
                attn.xlayer_filter_sink = True
        elif index < teacher_layer:
            students.append(attn)
    if not students:
        raise ValueError("no route layers before the teacher layer")
    return teacher, students


def xlayer_soft_kl_loss(
    teacher_priorities: torch.Tensor,
    student_priorities: list[torch.Tensor],
    remote: torch.Tensor,
    topk: int,
    temperature: float = 0.5,
    kl_direction: str = "forward",
) -> tuple[torch.Tensor, dict[str, float]]:
    sentinel = torch.finfo(torch.float32).min
    usable = remote.any(-1)
    if not student_priorities:
        raise RuntimeError("cross-layer distillation has no student layers")
    if not bool(usable.any()):
        loss = sum(student.sum() for student in student_priorities) * 0.0
        return loss, {"xlayer_rows": 0.0, "xlayer_teacher_overlap": 0.0}
    remote = remote[usable]
    t_temp = max(1.0e-3, float(temperature))
    teacher = teacher_priorities[usable].float() / t_temp
    target = teacher.masked_fill(~remote[:, None, :], sentinel).softmax(-1).mean(1)
    target = target * remote.float()
    target = target / target.sum(-1, keepdim=True).clamp_min(1.0e-12)
    target_log = target.clamp_min(1.0e-12).log()
    k = max(1, min(int(topk), int(remote.sum(-1).min().item())))
    t_top = target.masked_fill(~remote, -1.0).topk(k, dim=-1).indices
    t_mask = torch.zeros_like(target).scatter_(-1, t_top, 1.0)
    losses = []
    overlaps = []
    for student in student_priorities:
        student = student[usable].float()
        log_probs = student.masked_fill(~remote[:, None, :], sentinel).log_softmax(-1)
        rem_f = remote[:, None, :].float()
        log_probs_safe = log_probs.masked_fill(~remote[:, None, :], 0.0)
        target_log_safe = target_log[:, None, :].masked_fill(~remote[:, None, :], 0.0)
        if kl_direction == "forward":
            kl = (target[:, None, :] * (target_log_safe - log_probs_safe) * rem_f).sum(-1).mean()
        elif kl_direction == "reverse":
            s_prob = log_probs.exp() * rem_f
            kl = (s_prob * (log_probs_safe - target_log_safe) * rem_f).sum(-1).mean()
        elif kl_direction == "symmetric":
            s_prob = log_probs.exp() * rem_f
            fkl = (target[:, None, :] * (target_log_safe - log_probs_safe) * rem_f).sum(-1).mean()
            rkl = (s_prob * (log_probs_safe - target_log_safe) * rem_f).sum(-1).mean()
            kl = 0.5 * (fkl + rkl)
        else:
            raise ValueError(f"unsupported kl_direction={kl_direction}")
        losses.append(kl)
        with torch.no_grad():
            student_prob = log_probs.exp().mean(1)
            student_top = student_prob.masked_fill(~remote, -1.0).topk(k, dim=-1).indices
            picked = torch.zeros_like(student_prob).scatter_(-1, student_top, 1.0)
            overlaps.append(float(((picked * t_mask).sum(-1) / k).mean()))
    return torch.stack(losses).mean(), {
        "xlayer_rows": float(usable.sum().item()),
        "xlayer_teacher_overlap": sum(overlaps) / len(overlaps),
    }


def collect_xlayer_distill(
    teacher,
    students: list[torch.nn.Module],
    topk: int,
    *,
    mode: str = "last",
    temperature: float = 0.5,
    teacher_head: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if mode == "hidden":
        for h in getattr(teacher, "_xlayer_handles", []):
            h.remove()
        teacher._xlayer_handles = []
        t_full = getattr(teacher, "_xlayer_hidden", None)
        if t_full is None or any(getattr(s, "_xlayer_hidden", None) is None for s in students):
            raise RuntimeError("missing hidden states from a distillation layer")
        qmask = teacher._xlayer_hidden_qmask.bool().to(t_full.device)
        rows, positions = torch.where(qmask)
        if rows.numel() == 0:
            zero = sum(s._xlayer_hidden.sum() for s in students) * 0.0
            for s in students:
                s._xlayer_hidden = None
            teacher._xlayer_hidden = None
            return zero, {"xlayer_rows": 0.0, "xlayer_teacher_overlap": 0.0}
        t_h = t_full[rows, positions].detach().float()
        t_norm = torch.nn.functional.normalize(t_h, dim=-1)
        losses = []
        cos_sims = []
        for s in students:
            s_h = s._xlayer_hidden[rows, positions].float()
            s_norm = torch.nn.functional.normalize(s_h, dim=-1)
            cos = (s_norm * t_norm).sum(dim=-1)
            losses.append((1.0 - cos).mean())
            cos_sims.append(float(cos.detach().mean().item()))
            s._xlayer_hidden = None
        teacher._xlayer_hidden = None
        return torch.stack(losses).mean(), {
            "xlayer_rows": float(t_h.shape[0]),
            "xlayer_teacher_overlap": sum(cos_sims) / len(cos_sims),
        }
    if mode == "parallel_dense_soft_kl":
        pair_losses = []
        pair_overlaps = []
        rows_total = 0.0
        for t_attn, s_attn in zip(teacher, students):
            if t_attn.xlayer_priorities is None or s_attn.xlayer_priorities is None:
                raise RuntimeError("missing route/dense priorities in parallel_dense_soft_kl")
            pl, ps = xlayer_soft_kl_loss(
                t_attn.xlayer_priorities.detach(),
                [s_attn.xlayer_priorities],
                s_attn.xlayer_remote,
                topk,
                temperature=temperature,
            )
            pair_losses.append(pl)
            pair_overlaps.append(ps["xlayer_teacher_overlap"])
            rows_total = ps["xlayer_rows"]
            t_attn.xlayer_priorities = None
            t_attn.xlayer_remote = None
            t_attn.xlayer_query_mask = None
        return torch.stack(pair_losses).mean(), {
            "xlayer_rows": rows_total,
            "xlayer_teacher_overlap": sum(pair_overlaps) / len(pair_overlaps),
        }
    if teacher.xlayer_priorities is None or any(
        student.xlayer_priorities is None for student in students
    ):
        raise RuntimeError("missing route priorities from a distillation layer")
    remote = teacher.xlayer_remote
    for student in students:
        if not torch.equal(student.xlayer_remote, remote):
            raise RuntimeError("route layers disagree on the remote chunk mask")

    if mode == "chain":
        chain = list(students) + [teacher]
        pair_losses = []
        pair_overlaps = []
        rows_total = 0.0
        for s_layer, t_layer in zip(chain[:-1], chain[1:]):
            pl, ps = xlayer_distill_loss(
                t_layer.xlayer_priorities.detach(),
                [s_layer.xlayer_priorities],
                remote,
                topk,
            )
            pair_losses.append(pl)
            pair_overlaps.append(ps["xlayer_teacher_overlap"])
            rows_total = ps["xlayer_rows"]
        return torch.stack(pair_losses).mean(), {
            "xlayer_rows": rows_total,
            "xlayer_teacher_overlap": sum(pair_overlaps) / len(pair_overlaps),
        }

    if mode == "soft_kl_besthead":
        h = int(teacher_head or 0)
        best = teacher.xlayer_priorities[:, h : h + 1, :].expand_as(teacher.xlayer_priorities)
        return xlayer_soft_kl_loss(
            best,
            [student.xlayer_priorities for student in students],
            remote,
            topk,
            temperature=temperature,
        )

    if mode == "soft_kl_replace_sink_kv":
        sink_h = int(teacher_head if teacher_head is not None else 1)
        t_prio = teacher.xlayer_priorities.detach().float().clone()
        keep = [i for i in range(t_prio.shape[1]) if i != sink_h]
        temp = max(float(temperature), 1e-4)
        masked = t_prio[:, keep, :].masked_fill(~remote.unsqueeze(1), float("-inf"))
        probs = torch.softmax(masked / temp, dim=-1)
        mix_prob = probs.mean(dim=1)  # [rows, chunks]
        t_prio[:, sink_h, :] = torch.log(mix_prob.clamp_min(1e-12)) * temp
        return xlayer_soft_kl_loss(
            t_prio,
            [student.xlayer_priorities for student in students],
            remote,
            topk,
            temperature=temperature,
        )

    if mode == "self_dense_soft_kl":
        if getattr(teacher, "xlayer_dense_priorities", None) is None:
            raise RuntimeError("missing self-dense teacher priorities on teacher layer")
        l_self, s_self = xlayer_soft_kl_loss(
            teacher.xlayer_dense_priorities.detach(),
            [teacher.xlayer_priorities],
            remote,
            topk,
            temperature=temperature,
        )
        l_prev, s_prev = xlayer_soft_kl_loss(
            teacher.xlayer_priorities.detach(),
            [student.xlayer_priorities for student in students],
            remote,
            topk,
            temperature=temperature,
        )
        return l_self + l_prev, {
            "xlayer_rows": s_prev["xlayer_rows"],
            "xlayer_teacher_overlap": 0.5 * (s_self["xlayer_teacher_overlap"] + s_prev["xlayer_teacher_overlap"]),
        }

    if mode == "soft_kl_rkl":
        return xlayer_soft_kl_loss(
            teacher.xlayer_priorities,
            [student.xlayer_priorities for student in students],
            remote,
            topk,
            temperature=temperature,
            kl_direction="reverse",
        )

    if mode == "soft_kl_symkl":
        return xlayer_soft_kl_loss(
            teacher.xlayer_priorities,
            [student.xlayer_priorities for student in students],
            remote,
            topk,
            temperature=temperature,
            kl_direction="symmetric",
        )

    if mode in {"soft_kl", "last_dense_nosink_softkl", "last_dense_mean_softkl"}:
        return xlayer_soft_kl_loss(
            teacher.xlayer_priorities,
            [student.xlayer_priorities for student in students],
            remote,
            topk,
            temperature=temperature,
        )

    return xlayer_distill_loss(
        teacher.xlayer_priorities,
        [student.xlayer_priorities for student in students],
        remote,
        topk,
    )
