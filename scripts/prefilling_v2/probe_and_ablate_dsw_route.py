#!/usr/bin/env python3
"""Per-layer routing recall probe and causal ablation (local_only / random_topk)
for dense-sandwich sparse-routing checkpoints on RULER.

Standalone wrapper: does NOT modify prefilling_v2/ or eval_ruler.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch


def _load_eval_ruler():
    path = Path(__file__).resolve().parents[1] / "from_dense16k" / "eval_ruler.py"
    spec = importlib.util.spec_from_file_location("_eval_ruler_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_ablation_route_fn(ablation: str, seed: int = 7):
    import prefilling_v2.routing as routing_mod

    orig_route = routing_mod.route_topk_g7
    state = {"call": 0}

    def patched_route(
        q,
        lmks,
        local_lse,
        prior_bias,
        drop_mask,
        topk,
        chunk_size,
        window,
        *,
        training=True,
        use_gumbel=False,
        gumbel_scale=1.0,
        return_selected_gumbel=False,
        selection_mode="post_softmax",
    ):
        batch, seq_len, h_q, dim = q.shape
        chunks, h_kv, g = lmks.shape[1], lmks.shape[2], lmks.shape[3]
        assert h_q == h_kv * g

        if ablation == "local_only":
            indices = torch.full(
                (batch, seq_len, h_kv, topk), -1, dtype=torch.int32, device=q.device
            )
            scores = torch.full(
                (batch, seq_len, h_q, topk), float("-inf"), dtype=q.dtype, device=q.device
            )
            if return_selected_gumbel:
                return indices, scores, None
            return indices, scores

        if ablation == "random_topk":
            state["call"] += 1
            gen = torch.Generator(device=q.device)
            gen.manual_seed(int(seed) * 100003 + state["call"])
            k = min(int(topk), int(chunks))
            indices = torch.full(
                (batch, seq_len, h_kv, topk), -1, dtype=torch.int32, device=q.device
            )
            scores = torch.full(
                (batch, seq_len, h_q, topk), float("-inf"), dtype=q.dtype, device=q.device
            )
            lmks_f = lmks.float()  # [B, C, Hkv, 7, D]
            scale = 1.0 / math.sqrt(float(dim))
            step_l = 512
            for start in range(0, seq_len, step_l):
                end = min(seq_len, start + step_l)
                l_cur = end - start
                dm = drop_mask[:, start:end, :].bool()  # [B, l_cur, C]
                rp = torch.rand(
                    (batch, l_cur, h_kv, chunks),
                    device=q.device,
                    dtype=torch.float32,
                    generator=gen,
                )
                rp = rp.masked_fill(dm.unsqueeze(2), -1.0)
                vals, idx = torch.topk(rp, k=k, dim=-1)
                idx = torch.where(vals >= 0.0, idx, torch.full_like(idx, -1))
                indices[:, start:end, :, :k] = idx.to(torch.int32)

                q_cur = q[:, start:end].view(batch, l_cur, h_kv, g, dim).float()
                # [B, l_cur, Hkv, 7, C]
                all_s = torch.einsum("blhgd,bchgd->blhgc", q_cur, lmks_f) * scale
                safe_idx = idx.clamp_min(0).unsqueeze(3).expand(batch, l_cur, h_kv, g, k)
                sel_s = torch.gather(all_s, dim=-1, index=safe_idx)
                valid = (idx >= 0).unsqueeze(3).expand(batch, l_cur, h_kv, g, k)
                sel_s = sel_s.masked_fill(~valid, float("-inf"))
                scores[:, start:end, :, :k] = sel_s.reshape(batch, l_cur, h_q, k).to(q.dtype)

            if return_selected_gumbel:
                return indices, scores, None
            return indices, scores

        return orig_route(
            q,
            lmks,
            local_lse,
            prior_bias,
            drop_mask,
            topk,
            chunk_size,
            window,
            training=training,
            use_gumbel=use_gumbel,
            gumbel_scale=gumbel_scale,
            return_selected_gumbel=return_selected_gumbel,
            selection_mode=selection_mode,
        )

    return patched_route


def _find_evidence_chunks(
    input_ids: list[int],
    answer_start: int,
    outputs: list[str],
    tokenizer,
    chunk_size: int,
) -> list[int]:
    prompt_ids = input_ids[:answer_start]
    found: set[int] = set()
    for out in outputs:
        text = str(out).strip()
        if not text:
            continue
        candidates = []
        for variant in (text, " " + text, text + ".", " " + text + "."):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                candidates.append(ids)
        # Filter out landmark slots when matching contiguous token spans in text slots
        text_positions = [i for i in range(len(prompt_ids)) if (i % chunk_size) != (chunk_size - 1)]
        text_tokens = [prompt_ids[i] for i in text_positions]
        for sub in candidates:
            m = len(sub)
            if m == 0 or m > len(text_tokens):
                continue
            first = sub[0]
            for pos in range(len(text_tokens) - m + 1):
                if text_tokens[pos] == first and text_tokens[pos : pos + m] == sub:
                    for k in range(m):
                        found.add(text_positions[pos + k] // chunk_size)
    return sorted(found)


def run_probe_eval(args: argparse.Namespace) -> None:
    import prefilling_v2.attention as attn_mod
    import prefilling_v2.fastdllm_attention as fd_attn_mod
    import prefilling_v2.routing as routing_mod
    from prefilling_v2.attention import _route_weights_torch
    from prefilling_v2.data import RulerDenoisingSynthesizer
    from prefilling_v2.longbench_eval import build_generation_layout, shard_indices
    from prefilling_v2.train_fulltext import (
        _build_model_and_tokenizer,
        _set_seed,
        parse_args as parse_training_args,
        resolve_landmark_token_id,
    )
    from scripts.prefilling_v2.eval_longbench_mfen import (
        configure_eval_trainables,
        load_trainables,
    )

    er = _load_eval_ruler()
    data_path = Path(args.data_dir) / f"len{args.max_seq_len}" / args.task / "validation.jsonl"
    rows = er.load_jsonl(data_path) if data_path.is_file() else [{} for _ in range(args.num_samples)]
    if not rows:
        rows = [{} for _ in range(args.num_samples)]
    rows = rows[: args.num_samples]
    assigned = shard_indices(len(rows), args.rank, args.world_size)

    out_dir = Path(args.output_dir) / f"len{args.max_seq_len}" / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"probe-rank-{args.rank}.jsonl"
    done = {int(r["index"]) for r in er.load_jsonl(shard_path) if "index" in r}
    pending = [i for i in assigned if i not in done]
    if not pending:
        print(json.dumps({"rank": args.rank, "pending": 0, "task": args.task}), flush=True)
        return

    training_args = parse_training_args(
        ["--config", args.training_config, "--no_gradient_checkpointing"]
    )
    er.apply_yarn(training_args, args.max_seq_len)
    _set_seed(args.seed + args.rank)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model, tokenizer, plan = _build_model_and_tokenizer(training_args, device)
    configure_eval_trainables(model, training_args)
    load_trainables(model, Path(args.checkpoint))
    model.eval()

    route_layers = list(getattr(plan, "route_layers", []) or [])
    chunk_size = int(training_args.chunk_size)
    landmark_token_id = int(resolve_landmark_token_id(training_args, tokenizer, model))
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    slots = er.text_slot_budget(args.max_seq_len, is_route=True, chunk_size=chunk_size)
    synthesizer = RulerDenoisingSynthesizer(tokenizer, task_ids=(er.TASK_SYNTH_ID[args.task],))

    orig_route = routing_mod.route_topk_g7
    ctx = {"q_pos": None, "ev_chunks": [], "layer_idx": 0, "layer_stats": {}}

    def probe_route(
        q,
        lmks,
        local_lse,
        prior_bias,
        drop_mask,
        topk,
        c_size,
        window,
        *,
        training=True,
        use_gumbel=False,
        gumbel_scale=1.0,
        return_selected_gumbel=False,
        selection_mode="post_softmax",
    ):
        res = orig_route(
            q,
            lmks,
            local_lse,
            prior_bias,
            drop_mask,
            topk,
            c_size,
            window,
            training=training,
            use_gumbel=use_gumbel,
            gumbel_scale=gumbel_scale,
            return_selected_gumbel=return_selected_gumbel,
            selection_mode=selection_mode,
        )
        indices, selected_scores = res[0], res[1]
        layer_id = route_layers[ctx["layer_idx"] % len(route_layers)] if route_layers else ctx["layer_idx"]
        ctx["layer_idx"] += 1

        q_pos = ctx["q_pos"]
        ev_all = ctx["ev_chunks"]
        if q_pos is not None and len(ev_all) > 0:
            q_idx = q_pos.to(q.device)
            sel_i = indices[:, q_idx]  # [1, Q, Hkv, K]
            sel_s = selected_scores[:, q_idx]  # [1, Q, Hq, K]
            lse_q = local_lse[:, q_idx].reshape(1, q_idx.numel(), -1)  # [1, Q, Hq]
            dm_q = drop_mask[:, q_idx].bool()  # [1, Q, C]

            # Valid remote evidence chunks for the first answer query position
            dm0 = dm_q[0, 0]  # [C]
            remote_ev = [c for c in ev_all if c < dm0.numel() and not bool(dm0[c].item())]
            n_valid_remote = int((~dm0).sum().item())
            if remote_ev and n_valid_remote > 0:
                ev_t = torch.tensor(remote_ev, device=sel_i.device, dtype=sel_i.dtype)  # [E]
                # [Q, Hkv, K, E]
                hits = (sel_i[0].unsqueeze(-1) == ev_t.view(1, 1, 1, -1)).any(dim=2)  # [Q, Hkv, E]
                recall_32 = float(hits.float().mean().item())
                any_head_recall = float(hits.any(dim=1).float().mean().item())
                top1_hit = float((sel_i[0, :, :, 0].unsqueeze(-1) == ev_t.view(1, 1, -1)).any(dim=-1).float().mean().item())
                rand_recall = min(float(topk), float(n_valid_remote)) / float(n_valid_remote)
            else:
                recall_32 = float("nan")
                any_head_recall = float("nan")
                top1_hit = float("nan")
                rand_recall = float("nan")

            rw, _ = _route_weights_torch(
                sel_s,
                sel_i,
                prior_bias,
                lse_q.float().contiguous(),
                temperature=1.0,
            )
            w_remote = float(rw.float().sum(dim=-1).mean().item())
            ctx["layer_stats"][str(layer_id)] = {
                "recall_32": recall_32,
                "any_head_recall_32": any_head_recall,
                "top1_hit": top1_hit,
                "w_remote": w_remote,
                "rand_recall_32": rand_recall,
                "n_remote_ev": len(remote_ev),
                "n_valid_remote": n_valid_remote,
            }
        return res

    with ExitStack() as stack:
        stack.enter_context(patch.object(routing_mod, "route_topk_g7", probe_route))
        stack.enter_context(patch.object(fd_attn_mod, "route_topk_g7", probe_route))
        with torch.no_grad():
            for index in pending:
                example = rows[index] if index < len(rows) else {}
                prompt_ids, answer_tokens, outputs = er.pack_route_style_prompt(
                    tokenizer=tokenizer,
                    synthesizer=synthesizer,
                    task=args.task,
                    text_slots=slots,
                    sample_index=index,
                    example=example,
                    block_length=args.block_length,
                )
                layout = build_generation_layout(
                    prompt_ids=prompt_ids,
                    answer_tokens=answer_tokens,
                    physical_length=args.max_seq_len,
                    chunk_size=chunk_size,
                    mask_token_id=int(tokenizer.mask_token_id),
                    pad_token_id=int(pad_token_id),
                    landmark_token_id=landmark_token_id,
                )
                ans_start = int(layout.answer_positions.min().item())
                ev_chunks = _find_evidence_chunks(
                    layout.input_ids.tolist(), ans_start, outputs, tokenizer, chunk_size
                )
                ctx["q_pos"] = layout.answer_positions
                ctx["ev_chunks"] = ev_chunks
                ctx["layer_idx"] = 0
                ctx["layer_stats"] = {}

                model(
                    input_ids=layout.input_ids.unsqueeze(0).to(device),
                    attention_mask=layout.attention_mask.unsqueeze(0).to(device),
                    position_ids=layout.position_ids.unsqueeze(0).to(device),
                    use_cache=False,
                )
                rec = {
                    "index": index,
                    "task": args.task,
                    "max_seq_len": args.max_seq_len,
                    "n_ev_chunks": len(ev_chunks),
                    "layers": ctx["layer_stats"],
                }
                with shard_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
    print(json.dumps({"rank": args.rank, "done": len(pending), "task": args.task}), flush=True)


def run_probe_merge(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir) / f"len{args.max_seq_len}" / args.task
    records = {}
    for rank in range(args.world_size):
        p = out_dir / f"probe-rank-{rank}.jsonl"
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                records[int(r["index"])] = r
    agg = defaultdict(lambda: defaultdict(list))
    for r in records.values():
        for lid, stats in r.get("layers", {}).items():
            for k in ("recall_32", "any_head_recall_32", "top1_hit", "w_remote", "rand_recall_32"):
                v = stats.get(k)
                if v is not None and not math.isnan(v):
                    agg[lid][k].append(float(v))
    summary = {
        "task": args.task,
        "max_seq_len": args.max_seq_len,
        "n_samples": len(records),
        "layers": {},
    }
    for lid in sorted(agg.keys(), key=lambda x: int(x)):
        summary["layers"][lid] = {
            k: round(sum(vs) / len(vs), 4) if vs else None for k, vs in agg[lid].items()
        }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def run_ablate(ablation: str, seed: int, eval_ruler_argv: list[str]) -> None:
    import prefilling_v2.fastdllm_attention as fd_attn_mod
    import prefilling_v2.routing as routing_mod

    er = _load_eval_ruler()
    patched = _make_ablation_route_fn(ablation=ablation, seed=seed)
    old_argv = sys.argv
    sys.argv = ["eval_ruler.py"] + eval_ruler_argv
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(routing_mod, "route_topk_g7", patched))
            stack.enter_context(patch.object(fd_attn_mod, "route_topk_g7", patched))
            er.main()
    finally:
        sys.argv = old_argv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["probe", "ablate"], required=True)
    parser.add_argument("--ablation", choices=["local_only", "random_topk"], default="local_only")
    parser.add_argument("--mode", choices=["eval", "merge"], default="eval")
    parser.add_argument("--data_dir", default="data/ruler-probes")
    parser.add_argument("--training_config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output_dir")
    parser.add_argument("--task")
    parser.add_argument("--max_seq_len", type=int)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args, unknown = parser.parse_known_args()

    if args.action == "ablate":
        if unknown and unknown[0] == "--":
            unknown = unknown[1:]
        run_ablate(args.ablation, args.seed, unknown)
        return

    if args.mode == "merge":
        run_probe_merge(args)
    else:
        run_probe_eval(args)


if __name__ == "__main__":
    main()
