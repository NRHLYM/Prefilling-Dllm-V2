#!/usr/bin/env python3
"""Separate LongBench failures into routing recall and model use of the right chunks.

Recall: on the route layers, what fraction of dense-attention mass and of the
gold answer span sits inside the chunks the router keeps.
Model: the same decode with those gold chunks forced into the top-K budget.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from prefilling_v2.diagnostic_helpers import RetrievalCase
from prefilling_v2.diagnostic_probe import RoutingProbe
from prefilling_v2.fastdllm_v1 import DreamRouteFastDLLM
from prefilling_v2.longbench_eval import (
    LONGBENCH_TASK_MAX_NEW_TOKENS,
    append_jsonl_fsync,
    build_fastdllm_block_layouts,
    build_generation_layout,
    load_resumable_jsonl,
    longbench_score,
    shard_indices,
)
from prefilling_v2.train_fulltext import (
    _build_model_and_tokenizer,
    _kernel_fallback_count,
    _set_seed,
    parse_args as parse_training_args,
)
from scripts.prefilling_v2.eval_longbench_mfen import (
    configure_eval_trainables,
    decode_answer,
    load_trainables,
    prompt_parts,
    tokenize_prompt,
)

QA_TASKS = (
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "passage_retrieval_en",
)
RECALL_KEYS = (
    "candidate_mass",
    "retained_mass",
    "local_mass",
    "remote_candidate_mass",
    "remote_retained_mass",
    "evidence_value_recall_before",
    "evidence_value_recall_after",
    "remote_evidence_recall_before",
    "remote_evidence_recall_after",
    "complete_fact_recall_before",
    "complete_fact_recall_after",
    "all_complete_facts_before",
    "all_complete_facts_after",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training_config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--prompt_config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--task", required=True, choices=QA_TASKS)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--physical_length", type=int, default=16384)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--local_window", type=int, default=256)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--route_impl", choices=("kernel", "torch"), default="kernel")
    parser.add_argument(
        "--oracle_variant",
        choices=("oracle_chunk", "oracle_top1", "oracle_top1_all"),
        default="oracle_chunk",
    )
    parser.add_argument(
        "--oracle_layers",
        type=str,
        default="",
        help="Optional comma-separated layer indices to apply oracle intervention (empty = all route layers).",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _kept_index(token_index: int, raw_len: int, head: int, tail: int) -> int | None:
    if token_index < head:
        return token_index
    tail_start = raw_len - tail
    if tail and token_index >= tail_start:
        return head + (token_index - tail_start)
    return None


def locate_evidence(tokenizer, context: str, answers: list[str], metadata: dict) -> list[list[int]]:
    """Map each answer string onto prompt-token positions that survived truncation."""
    raw_len = int(metadata["raw_context_tokens"])
    head = int(metadata["context_head_tokens"])
    tail = int(metadata["context_tail_tokens"])
    context_start = int(metadata["query_start_token"]) - head - tail
    spans: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    haystack = context.lower()
    for answer in answers:
        needle = " ".join(str(answer).split())
        if len(needle) < 2:
            continue
        # Gold strings often keep a trailing period that the passage does not.
        stripped = needle.rstrip(".,;:!?\"'`")
        needles = [needle] if len(stripped) < 2 or stripped == needle else [needle, stripped]
        start = 0
        found = 0
        while found < 3:
            at = -1
            matched = needle
            for candidate in needles:
                at = haystack.find(candidate.lower(), start)
                if at >= 0:
                    matched = candidate
                    break
            needle = matched
            if at < 0:
                break
            if len(needle) < 8:
                left = context[at - 1] if at else " "
                right = context[at + len(needle)] if at + len(needle) < len(context) else " "
                if left.isalnum() or right.isalnum():
                    start = at + 1
                    continue
            token_start = len(tokenizer(context[:at], add_special_tokens=False).input_ids)
            token_end = len(tokenizer(context[: at + len(needle)], add_special_tokens=False).input_ids)
            kept = []
            for token_index in range(token_start, token_end):
                mapped = _kept_index(token_index, raw_len, head, tail)
                if mapped is not None:
                    kept.append(context_start + mapped)
            found += 1
            start = at + max(len(needle), 1)
            key = (kept[0], kept[-1]) if kept else None
            if kept and key not in seen:
                seen.add(key)
                spans.append(kept)
    return spans


def _mean(records: list[dict], key: str) -> float | None:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def recall_summary(records: list[dict]) -> dict:
    route = [record for record in records if record.get("model_kind") == "route" and record.get("forward_index") == 0]
    summary = {key: _mean(route, key) for key in RECALL_KEYS}
    summary["route_observations"] = len(route)
    return summary


def _torch_selected_attention(
    q,
    k,
    v,
    weights,
    indices,
    block_size=64,
    sm_scale=None,
    mask_last_token=True,
    key_valid=None,
    token_keep=None,
    slope=None,
    **_unused,
):
    """Selected-chunk attention in PyTorch.

    The TileLang kernel used for this step has a cross-thread race on this
    GPU, so inference uses the same math as ``hils_torch_ref``: softmax inside
    each selected chunk, then the already-normalized chunk weight.
    """
    batch, query_len, query_heads, dim = q.shape
    kv_len, kv_heads = k.shape[1], k.shape[2]
    if query_heads % kv_heads:
        raise ValueError(f"query heads {query_heads} are not divisible by {kv_heads}")
    group = query_heads // kv_heads
    selected = indices.shape[-1]
    if sm_scale is None:
        sm_scale = dim ** -0.5
    if kv_len % block_size:
        raise ValueError(f"kv length {kv_len} is not divisible by chunk size {block_size}")
    chunks = kv_len // block_size
    key_chunks = k.view(batch, chunks, block_size, kv_heads, dim)
    value_chunks = v.view(batch, chunks, block_size, kv_heads, v.shape[-1])
    output = torch.empty(batch, query_len, query_heads, v.shape[-1], device=q.device, dtype=q.dtype)
    tile = 128
    offsets = torch.arange(block_size, device=q.device)
    batch_index = torch.arange(batch, device=q.device).view(batch, 1, 1, 1)
    head_index = torch.arange(kv_heads, device=q.device).view(1, 1, kv_heads, 1)
    for start in range(0, query_len, tile):
        end = min(query_len, start + tile)
        width = end - start
        chosen = indices[:, start:end]
        valid = chosen >= 0
        safe = chosen.clamp(0, chunks - 1).long()
        batch_ix = batch_index.expand(batch, width, kv_heads, selected)
        head_ix = head_index.expand(batch, width, kv_heads, selected)
        gathered_k = key_chunks[batch_ix, safe, :, head_ix, :]
        gathered_v = value_chunks[batch_ix, safe, :, head_ix, :]
        query = q[:, start:end].float().view(batch, width, kv_heads, group, dim)
        scores = torch.einsum("bthgd,bthscd->bthgsc", query, gathered_k.float()) * float(sm_scale)
        if slope is not None:
            distance = (block_size - 2 - offsets).clamp_min(0).float()
            scores = scores - slope.float().view(1, 1, kv_heads, group, 1, 1) * distance.view(1, 1, 1, 1, 1, block_size)
        if mask_last_token:
            scores[..., -1] = float("-inf")
        scores = scores.masked_fill(~valid[:, :, :, None, :, None], float("-inf"))
        positions = safe.unsqueeze(-1) * block_size + offsets
        if key_valid is not None:
            keep_key = key_valid.to(torch.int32).gather(
                1, positions.reshape(batch, -1).clamp(0, kv_len - 1)
            ).view(positions.shape).bool()
            scores = scores.masked_fill(~keep_key[:, :, :, None, :, :], float("-inf"))
        if token_keep is not None:
            keep_token = token_keep[:, start:end].bool()
            scores = scores.masked_fill(~keep_token[:, :, :, None, :, :], float("-inf"))
        masked = ~torch.isfinite(scores).any(dim=-1, keepdim=True)
        probabilities = torch.softmax(scores.masked_fill(masked, 0), dim=-1).masked_fill(masked, 0)
        mixed = torch.einsum("bthgsc,bthscd->bthgsd", probabilities, gathered_v.float())
        gate = weights[:, start:end].float().view(batch, width, kv_heads, group, selected)
        gate = gate.masked_fill(~valid[:, :, :, None, :], 0)
        combined = torch.einsum("bthgsd,bthgs->bthgd", mixed, gate)
        output[:, start:end] = combined.reshape(batch, width, query_heads, v.shape[-1]).to(q.dtype)
    return output


def _install_torch_selected_attention() -> None:
    import ops.bidir_output_fusion_tilelang as fusion
    import ops.chunk_attn_pool_gqa_tilelang as pool
    import ops.hils_fwd_bwd_head as hils
    import prefilling_v2.routing as routing

    hils.HiLS_block_M_head = _torch_selected_attention
    routing.HiLS_block_M_head = _torch_selected_attention

    def _pool(mu_q, k_chunked, key_valid, sm_scale=None):
        if sm_scale is None:
            sm_scale = mu_q.shape[-1] ** -0.5
        return pool._compact_pool_torch(mu_q, k_chunked, key_valid, float(sm_scale))

    def _fuse(remote_output, local_output, local_weight):
        combined = remote_output.float() + local_weight.float().unsqueeze(-1) * local_output.float()
        return combined.to(dtype=remote_output.dtype)

    pool.chunk_attn_pool_gqa = _pool
    fusion.fuse_route_outputs = _fuse


def run_variant(decoder, probe, case, layout, blocks, device, tokenizer, variant: str, meta: dict, *, observe: bool) -> dict:
    probe.begin(case, layout, meta, variant, observe=observe)
    ids = layout.input_ids.unsqueeze(0).to(device)
    valid = layout.attention_mask.unsqueeze(0).to(device)
    positions = layout.position_ids.unsqueeze(0).to(device)
    landmarks = layout.landmark_positions.to(device)
    generated, stats = decoder.generate(
        input_ids=ids,
        attention_mask=valid,
        position_ids=positions,
        blocks=blocks,
        landmark_positions=landmarks,
    )
    answer_ids = generated[0, layout.answer_positions.to(device)].tolist()
    prediction = decode_answer(tokenizer, answer_ids)
    print(json.dumps({"variant": variant, "answer_head": answer_ids[:16], "raw": tokenizer.decode(answer_ids[:32], skip_special_tokens=False)}, ensure_ascii=False), flush=True)
    fallback = _kernel_fallback_count(decoder._core())
    if fallback:
        raise RuntimeError(f"kernel fallback count became {fallback}")
    return {
        "prediction": prediction,
        "finished_in_prefill": stats.cached_forwards == 0,
        "full_prefills": stats.full_prefills,
        "cached_forwards": stats.cached_forwards,
        "changed_chunk_slots": int(probe.interventions["changed_chunk_slots"]),
        "top1_slot_weight": (
            float(probe.interventions["top1_weight_sum"]) / int(probe.interventions["top1_weight_count"])
            if int(probe.interventions.get("top1_weight_count", 0))
            else None
        ),
        "recall": recall_summary(probe.records),
    }


def main() -> None:
    args = build_parser().parse_args()
    examples = _read_jsonl(Path(args.data_root) / f"{args.task}.jsonl")
    assigned = shard_indices(len(examples), args.rank, args.world_size)
    if args.limit > 0:
        assigned = assigned[: args.limit]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.task}-rank-{args.rank}.jsonl"
    done = {int(record["index"]) for record in load_resumable_jsonl(output_path)}
    pending = [index for index in assigned if index not in done]
    templates = json.loads(Path(args.prompt_config).read_text(encoding="utf-8"))
    template = templates[args.task]
    answer_tokens = LONGBENCH_TASK_MAX_NEW_TOKENS[args.task]
    training = parse_training_args(["--config", args.training_config, "--no_gradient_checkpointing"])
    if (
        training.max_length != args.physical_length
        or training.chunk_size != args.chunk_size
        or training.local_window != args.local_window
        or training.route_topk != args.topk
    ):
        raise ValueError("training config does not match the 16K route evaluation")
    _set_seed(args.seed + args.rank)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model, tokenizer, plan = _build_model_and_tokenizer(training, device)
    configure_eval_trainables(model, training)
    load_trainables(model, Path(args.checkpoint))
    model.eval()
    if args.route_impl == "torch":
        _install_torch_selected_attention()
    if os.environ.get("ROUTE_DEBUG") == "1":
        import prefilling_v2.fastdllm_v1 as fastdllm

        original_select = fastdllm.select_confidence_transfers

        def _select_and_report(logits, active_rows, *, threshold, mask_token_id):
            chosen_rows, token_ids, confidence = original_select(
                logits, active_rows, threshold=threshold, mask_token_id=mask_token_id
            )
            shown = getattr(_select_and_report, "shown", 0)
            if shown < 3:
                row = active_rows[:1].to(logits.device)
                scores = logits[0].index_select(0, row).float().clone()
                scores[0, mask_token_id] = float("-inf")
                probabilities = torch.softmax(scores, dim=-1)
                top_probability, top_token = probabilities.topk(5, dim=-1)
                print(json.dumps({
                    "active": int(active_rows.numel()),
                    "chosen": int(chosen_rows.numel()),
                    "confidence_max": float(confidence.max()),
                    "top_tokens": top_token[0].tolist(),
                    "top_probability": [round(float(value), 4) for value in top_probability[0].tolist()],
                }), flush=True)
                _select_and_report.shown = shown + 1
            return chosen_rows, token_ids, confidence

        fastdllm.select_confidence_transfers = _select_and_report
    if os.environ.get("ROUTE_DEBUG") == "1":
        core = model
        while not hasattr(getattr(core, "model", None), "layers") and hasattr(core, "model"):
            core = core.model
        for layer_index, layer in enumerate(core.model.layers):
            def _hook(module, _inputs, output, layer_index=layer_index):
                hidden = output[0] if isinstance(output, tuple) else output
                if not torch.isfinite(hidden).all():
                    bad = ~torch.isfinite(hidden)
                    print(json.dumps({"nan_layer": layer_index, "bad": int(bad.sum()), "numel": int(hidden.numel())}), flush=True)
            layer.register_forward_hook(_hook)
    decoder = DreamRouteFastDLLM(
        model=model,
        mask_token_id=int(tokenizer.mask_token_id),
        threshold=args.threshold,
        bootstrap="confidence",
    )
    real_slots = (args.physical_length // args.chunk_size) * (args.chunk_size - 1)
    max_prompt_tokens = real_slots - answer_tokens
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print(json.dumps({"rank": args.rank, "task": args.task, "pending": len(pending), "route_layers": plan.route_layers, "answer_tokens": answer_tokens}), flush=True)

    oracle_layers = (
        {int(x.strip()) for x in args.oracle_layers.split(",") if x.strip()}
        if args.oracle_layers.strip()
        else None
    )
    with RoutingProbe(decoder, max_queries=16, oracle_layers=oracle_layers) as probe:
        for ordinal, index in enumerate(pending, start=1):
            example = examples[index]
            prefix, context, _query = prompt_parts(template, example)
            del prefix
            prompt_ids, metadata = tokenize_prompt(tokenizer, template, example, max_prompt_tokens)
            answers = [str(answer) for answer in example.get("answers", [])]
            spans = locate_evidence(tokenizer, context, answers, metadata)
            case = RetrievalCase(
                prompt_ids=prompt_ids,
                evidence_values=spans,
                evidence_facts=spans,
                question_start=int(metadata["query_start_token"]),
                answers=answers,
                task=args.task,
                seed=args.seed + index,
                depth=0.0,
            )
            layout = build_generation_layout(
                prompt_ids=prompt_ids,
                answer_tokens=answer_tokens,
                physical_length=args.physical_length,
                chunk_size=args.chunk_size,
                mask_token_id=int(tokenizer.mask_token_id),
                pad_token_id=int(pad_token_id),
                landmark_token_id=int(tokenizer.mask_token_id),
            )
            blocks = build_fastdllm_block_layouts(layout, logical_block_size=args.block_length, chunk_size=args.chunk_size)
            meta = {"task": args.task, "index": index}
            baseline = None
            baseline_error = None
            for _attempt in range(3):
                try:
                    baseline = run_variant(
                        decoder, probe, case, layout, blocks, device, tokenizer, "baseline", meta, observe=bool(spans)
                    )
                    break
                except RuntimeError as exc:
                    baseline_error = str(exc)
                    if "non-finite" not in baseline_error:
                        raise
            oracle = None
            oracle_error = None
            if baseline is not None and spans:
                for _attempt in range(3):
                    try:
                        oracle = run_variant(
                            decoder, probe, case, layout, blocks, device, tokenizer, args.oracle_variant, meta, observe=True
                        )
                        oracle_error = None
                        break
                    except ValueError as exc:
                        oracle_error = str(exc)
                        break
                    except RuntimeError as exc:
                        oracle_error = str(exc)
                        if "non-finite" not in oracle_error:
                            raise
            all_classes = example.get("all_classes")
            if baseline is None:
                record = {
                    "task": args.task,
                    "index": index,
                    "answers": answers,
                    "evidence_spans": len(spans),
                    "evidence_tokens": sum(len(span) for span in spans),
                    "truncation_mode": metadata["truncation_mode"],
                    "baseline_error": baseline_error,
                }
                append_jsonl_fsync(output_path, record)
                print(json.dumps({"task": args.task, "progress": f"{ordinal}/{len(pending)}", "index": index, "baseline_error": baseline_error, "evidence_spans": len(spans)}, ensure_ascii=False), flush=True)
                continue
            base_score, metric = longbench_score(args.task, baseline["prediction"], answers, all_classes=all_classes)
            record = {
                "task": args.task,
                "index": index,
                "metric": metric,
                "answers": answers,
                "evidence_spans": len(spans),
                "evidence_tokens": sum(len(span) for span in spans),
                "truncation_mode": metadata["truncation_mode"],
                "baseline_score": base_score,
                "baseline_prediction": baseline["prediction"],
                "baseline_recall": baseline["recall"],
                "baseline_full_prefills": baseline["full_prefills"],
            }
            if oracle is not None:
                oracle_score, _metric = longbench_score(args.task, oracle["prediction"], answers, all_classes=all_classes)
                record.update(
                    oracle_score=oracle_score,
                    oracle_prediction=oracle["prediction"],
                    oracle_recall=oracle["recall"],
                    changed_chunk_slots=oracle["changed_chunk_slots"],
                    top1_slot_weight=oracle.get("top1_slot_weight"),
                )
            if oracle_error:
                record["oracle_error"] = oracle_error
            append_jsonl_fsync(output_path, record)
            print(json.dumps({"task": args.task, "progress": f"{ordinal}/{len(pending)}", "index": index, "baseline": base_score, "oracle": record.get("oracle_score"), "evidence_spans": len(spans)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
