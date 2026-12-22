#!/usr/bin/env python3
"""Attention Sink diagnostic (Exp 1: per-head sink audit, Exp 2: offline de-sink teacher comparison)
for Layer 27 Dense Teacher (v2-nqbs-sft-dsw-lastdense).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_teacher_score(score_rc: torch.Tensor, remote_rc: torch.Tensor, ev_chunks: list[int], topk: int = 32):
    """score_rc: [Q, C], remote_rc: [Q, C] bool."""
    dm0 = ~remote_rc[0]
    remote_ev = [c for c in ev_chunks if c < dm0.numel() and not bool(dm0[c].item())]
    n_valid = int(remote_rc[0].sum().item())
    if not remote_ev or n_valid == 0:
        return None
    k = min(int(topk), n_valid)
    masked = score_rc.masked_fill(~remote_rc, float("-inf"))
    top_idx = masked.topk(k, dim=-1).indices  # [Q, k]
    ev_t = torch.tensor(remote_ev, device=top_idx.device, dtype=top_idx.dtype)
    hits = (top_idx.unsqueeze(-1) == ev_t.view(1, 1, -1)).any(dim=1)  # [Q, E]
    recall_32 = float(hits.float().mean().item())
    top1_hit = float((top_idx[:, 0].unsqueeze(-1) == ev_t.view(1, -1)).any(dim=-1).float().mean().item())
    c0_hit = float((top_idx == 0).any(dim=-1).float().mean().item())
    return {"recall_32": recall_32, "top1_hit": top1_hit, "chunk0_in_top32": c0_hit}


def run_eval(args):
    from prefilling_v2.data import RulerDenoisingSynthesizer
    from prefilling_v2.kernel_utils import remote_drop_mask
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

    root = Path(__file__).resolve().parents[1]
    er = _load_mod(root / "from_dense16k" / "eval_ruler.py", "_er_mod")
    pa = _load_mod(root / "prefilling_v2" / "probe_and_ablate_dsw_route.py", "_pa_mod")

    data_path = Path(args.data_dir) / f"len{args.max_seq_len}" / args.task / "validation.jsonl"
    rows = er.load_jsonl(data_path) if data_path.is_file() else [{} for _ in range(args.num_samples)]
    rows = (rows or [{} for _ in range(args.num_samples)])[: args.num_samples]
    assigned = shard_indices(len(rows), args.rank, args.world_size)

    out_dir = Path(args.output_dir) / f"len{args.max_seq_len}" / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"sink-rank-{args.rank}.jsonl"
    if shard_path.is_file():
        shard_path.unlink()

    training_args = parse_training_args(
        ["--config", args.training_config, "--no_gradient_checkpointing"]
    )
    er.apply_yarn(training_args, args.max_seq_len)
    _set_seed(args.seed + args.rank)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model, tokenizer, plan = _build_model_and_tokenizer(training_args, device)
    configure_eval_trainables(model, training_args)
    load_trainables(model, Path(args.checkpoint))
    model.eval()

    chunk_size = int(training_args.chunk_size)
    local_window = int(training_args.local_window)
    landmark_token_id = int(resolve_landmark_token_id(training_args, tokenizer, model))
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    slots = er.text_slot_budget(args.max_seq_len, is_route=True, chunk_size=chunk_size)
    synthesizer = RulerDenoisingSynthesizer(tokenizer, task_ids=(er.TASK_SYNTH_ID[args.task],))

    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = core.model.layers if hasattr(core, "model") else core.layers
    layer27_attn = layers[27].self_attn
    captured = {}

    def _hook(_mod, inputs, kwargs):
        captured["hidden_states"] = inputs[0] if inputs else kwargs["hidden_states"]
        captured["attention_mask"] = kwargs.get("attention_mask", inputs[1] if len(inputs) > 1 else None)
        captured["position_ids"] = kwargs.get("position_ids", inputs[2] if len(inputs) > 2 else None)
        captured["position_embeddings"] = kwargs.get("position_embeddings")

    handle = layer27_attn.register_forward_pre_hook(_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            for index in assigned:
                example = rows[index] if index < len(rows) else {}
                prompt_ids, answer_tokens, outputs = er.pack_route_style_prompt(
                    tokenizer=tokenizer,
                    synthesizer=synthesizer,
                    task=args.task,
                    text_slots=slots,
                    sample_index=index,
                    example=example,
                    block_length=32,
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
                ans_pos = layout.answer_positions.to(device)
                ans_start = int(ans_pos.min().item())
                ev_chunks = pa._find_evidence_chunks(
                    layout.input_ids.tolist(), ans_start, outputs, tokenizer, chunk_size
                )
                captured.clear()
                model(
                    input_ids=layout.input_ids.unsqueeze(0).to(device),
                    attention_mask=layout.attention_mask.unsqueeze(0).to(device),
                    position_ids=layout.position_ids.unsqueeze(0).to(device),
                    use_cache=False,
                )
                q_blhd, k_blhd, _ = layer27_attn._project_qkv_blhd(
                    captured["hidden_states"],
                    captured["position_ids"],
                    captured["position_embeddings"],
                )
                B, L, Hq, D = q_blhd.shape
                Hkv = k_blhd.shape[2]
                G = Hq // Hkv
                C = L // chunk_size
                key_valid = layout.attention_mask.unsqueeze(0).to(device=device, dtype=torch.bool)
                pos_idx = torch.arange(L, device=device)
                is_content = (pos_idx % chunk_size) != (chunk_size - 1)
                content_valid = key_valid & is_content.unsqueeze(0)
                dropped = remote_drop_mask(key_valid, local_window, chunk_size)  # [1, L, C]

                # Sample 32 background prompt positions (content tokens before answer)
                bg_step = max(1, (ans_start - 128) // 32)
                bg_pos = torch.arange(64, max(65, ans_start - 64), bg_step, device=device)[:32]
                all_pos = torch.cat([ans_pos, bg_pos], dim=0)
                n_ans = ans_pos.numel()

                q_sel = q_blhd[0, all_pos].float().reshape(all_pos.numel(), Hkv, G, D)
                k_all = k_blhd[0].float()  # [L, Hkv, D]
                logits = torch.einsum("rhgd,lhd->rhgl", q_sel, k_all) * (1.0 / math.sqrt(D))
                logits = logits.masked_fill(~content_valid[0][None, None, None, :], float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                # [R, Hkv, G, C]
                cmass = probs.reshape(all_pos.numel(), Hkv, G, C, chunk_size).sum(dim=-1)
                ans_mass = cmass[:n_ans]  # [Q, Hkv, G, C]
                bg_mass = cmass[n_ans:].mean(dim=0)  # [Hkv, G, C]
                remote_q = ~dropped[0, ans_pos].bool()  # [Q, C]

                # Last valid chunk before answer
                last_valid_c = max(0, (ans_start - 1) // chunk_size)
                # Exp 1: per-head metrics for all 28 heads
                per_head = []
                head_sink_scores = []
                for h in range(Hkv):
                    for g in range(G):
                        hm = ans_mass[:, h, g, :]  # [Q, C]
                        bm = bg_mass[h, g, :]  # [C]
                        c0_m = float(hm[:, 0].mean().item())
                        bd_m = float((hm[:, 0] + hm[:, min(1, C-1)] + hm[:, last_valid_c]).mean().item())
                        ev_m = float(hm[:, ev_chunks].sum(dim=-1).mean().item()) if ev_chunks else 0.0
                        diff_l1 = float((hm - bm.unsqueeze(0)).abs().sum(dim=-1).mean().item())
                        ev_res = _eval_teacher_score(hm, remote_q, ev_chunks, topk=32)
                        head_sink_scores.append(bd_m)
                        per_head.append({
                            "head": h * G + g,
                            "kv": h,
                            "g": g,
                            "c0_mass": c0_m,
                            "boundary_mass": bd_m,
                            "ev_mass": ev_m,
                            "diff_l1": diff_l1,
                            "recall_32": ev_res["recall_32"] if ev_res else None,
                            "top1_hit": ev_res["top1_hit"] if ev_res else None,
                            "c0_top32": ev_res["chunk0_in_top32"] if ev_res else None,
                        })

                # Exp 2: offline teacher aggregation comparison
                # (a) orig_lastdense: log(mass).amax(dim=G) -> softmax over remote -> mean over Hkv
                prio_orig = ans_mass.clamp_min(1e-12).log().amax(dim=2)  # [Q, Hkv, C]
                p_orig = prio_orig.masked_fill(~remote_q[:, None, :], float("-inf")).softmax(-1).mean(1)

                # (b) mean_gqa: mean mass over all 28 heads
                p_mean = ans_mass.mean(dim=(1, 2))

                # (c) drop_sink_heads_50 & (d) drop_sink_heads_25 (per-sample dynamic low-sink heads)
                flat_mass = ans_mass.reshape(n_ans, Hq, C)
                flat_bg = bg_mass.reshape(Hq, C)
                sink_t = torch.tensor(head_sink_scores, device=device)
                keep50 = sink_t.argsort()[:14]
                keep25 = sink_t.argsort()[:7]
                p_nosink50 = flat_mass[:, keep50, :].mean(dim=1)
                p_nosink25 = flat_mass[:, keep25, :].mean(dim=1)

                # (e) debiased_centered: mass(q_ans) - mass(q_bg), drop chunk 0
                deb = (flat_mass - flat_bg.unsqueeze(0)).mean(dim=1)
                deb[:, 0] = float("-inf")

                # (f) debiased_nosink50: centered on top-14 non-sink heads, drop chunk 0
                deb50 = (flat_mass[:, keep50, :] - flat_bg[keep50, :].unsqueeze(0)).mean(dim=1)
                deb50[:, 0] = float("-inf")

                # (g) max_debiased: max over heads of (ans_mass - bg_mass)
                deb_max = (flat_mass - flat_bg.unsqueeze(0)).amax(dim=1)
                deb_max[:, 0] = float("-inf")

                recipes = {}
                for rname, score_rc in [
                    ("orig_lastdense", p_orig),
                    ("mean_gqa", p_mean),
                    ("nosink_heads_50", p_nosink50),
                    ("nosink_heads_25", p_nosink25),
                    ("debiased_mean", deb),
                    ("debiased_nosink50", deb50),
                    ("debiased_max", deb_max),
                ]:
                    recipes[rname] = _eval_teacher_score(score_rc, remote_q, ev_chunks, topk=32)

                rec = {
                    "index": index,
                    "n_ev": len(ev_chunks),
                    "per_head": per_head,
                    "recipes": recipes,
                }
                with shard_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
    finally:
        handle.remove()
    print(json.dumps({"rank": args.rank, "done": len(assigned)}), flush=True)


def run_merge(args):
    out_dir = Path(args.output_dir) / f"len{args.max_seq_len}" / args.task
    recs = []
    for r in range(args.world_size):
        p = out_dir / f"sink-rank-{r}.jsonl"
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    recs.append(json.loads(line))
    # Aggregate per-head
    heads = {h: {k: [] for k in ("c0_mass", "boundary_mass", "ev_mass", "diff_l1", "recall_32", "top1_hit", "c0_top32")} for h in range(28)}
    recipes = {}
    for rec in recs:
        for hd in rec["per_head"]:
            h = hd["head"]
            for k in heads[h]:
                if hd[k] is not None:
                    heads[h][k].append(hd[k])
        for rn, rv in rec["recipes"].items():
            if rv is None:
                continue
            recipes.setdefault(rn, {k: [] for k in rv})
            for k, v in rv.items():
                recipes[rn][k].append(v)

    head_sum = []
    for h in range(28):
        d = {"head": h, "kv": h // 7, "g": h % 7}
        for k, vs in heads[h].items():
            d[k] = round(sum(vs) / len(vs), 4) if vs else None
        head_sum.append(d)
    rec_sum = {rn: {k: round(sum(vs) / len(vs), 4) for k, vs in d.items()} for rn, d in recipes.items()}
    out = {"task": args.task, "max_seq_len": args.max_seq_len, "n": len(recs), "recipes": rec_sum, "per_head": head_sum}
    (out_dir / "sink_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"task": args.task, "len": args.max_seq_len, "n": len(recs), "recipes": rec_sum}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["eval", "merge"], required=True)
    p.add_argument("--data_dir", default="data/ruler-probes")
    p.add_argument("--training_config", default="configs/v2-nqbs-sft-dsw-lastdense.json")
    p.add_argument("--checkpoint", default="outputs/v2-nqbs-sft-dsw-lastdense/step-4109")
    p.add_argument("--output_dir", default="outputs/v2-nqbs-sft-dsw-lastdense/sink_probe")
    p.add_argument("--task", required=True)
    p.add_argument("--max_seq_len", type=int, required=True)
    p.add_argument("--num_samples", type=int, default=40)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if args.mode == "eval":
        run_eval(args)
    else:
        run_merge(args)


if __name__ == "__main__":
    main()
