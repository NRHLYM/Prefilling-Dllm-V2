#!/usr/bin/env python3
"""Per-route-layer hit rate of gold evidence chunks on RULER prompts.

One prefill of the step-5000 route model. A hit is a KV head whose top-32
includes a gold chunk that sits outside that query's local window.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/Data/prefilling-dllm/train")
os.chdir("/Data/prefilling-dllm/train")

from prefilling_v2.fastdllm_v1 import DreamRouteFastDLLM
from prefilling_v2.kernel_utils import remote_drop_mask
from prefilling_v2.longbench_eval import (
    build_generation_layout,
    physical_text_positions,
)
from prefilling_v2.train_fulltext import (
    _build_model_and_tokenizer,
    _set_seed,
    parse_args as parse_training_args,
    resolve_landmark_token_id,
)
from prefilling_v2.data import RulerDenoisingSynthesizer
from scripts.from_dense16k.eval_ruler import (
    TASK_SYNTH_ID,
    apply_yarn,
    haystack_token_ids,
    padded_answer_tokens,
)
from scripts.prefilling_v2.eval_longbench_mfen import (
    configure_eval_trainables,
    load_trainables,
)


TASKS = ("ruler_sn", "ruler_mkmq", "ruler_vt")
N = 8
PHYSICAL = 16384
CHUNK = 64
WINDOW = 256


def pack_with_evidence(tokenizer, synthesizer, task, slots, sample_index):
    base = haystack_token_ids(tokenizer, None, slots)
    vocab = max(int(getattr(tokenizer, "vocab_size", 1) or 1), 1)
    base[0] = (int(base[0]) + int(sample_index) * 1315423911) % vocab
    clean, target_mask, evidence = synthesizer.synthesize_with_evidence(
        torch.as_tensor(base, dtype=torch.long),
        task_id=TASK_SYNTH_ID[task],
    )
    answer_idx = target_mask.nonzero(as_tuple=False).flatten()
    if answer_idx.numel() <= 0:
        raise RuntimeError("empty answer span")
    answer_start = int(answer_idx[0].item())
    prompt_ids = clean[:answer_start].tolist()
    gold_len = int(clean.shape[0] - answer_start)
    answer_tokens = padded_answer_tokens(gold_len, 32)
    evidence_logical = evidence[:answer_start].nonzero(as_tuple=False).flatten()
    return prompt_ids, answer_tokens, evidence_logical


def score(indices, predictors, gold_chunks, dropped):
    """indices [L, Hkv, K], predictors [Q], gold_chunks [G], dropped [L, C]."""
    by_query = []
    hits = units = any_hits = 0
    recall_sum = 0.0
    for query in predictors.tolist():
        remote = gold_chunks[~dropped[query, gold_chunks].bool()]
        if remote.numel() == 0:
            continue
        selected = indices[query]
        remote_set = set(int(x) for x in remote.tolist())
        query_hit = False
        for head in range(selected.shape[0]):
            chosen = {int(x) for x in selected[head].tolist() if x >= 0}
            overlap = chosen & remote_set
            units += 1
            hits += int(bool(overlap))
            recall_sum += len(overlap) / len(remote_set)
            query_hit = query_hit or bool(overlap)
        any_hits += int(query_hit)
        by_query.append(len(remote_set))
    return {
        "hits": hits,
        "units": units,
        "recall_sum": recall_sum,
        "any_head_hits": any_hits,
        "queries": len(by_query),
        "gold_chunks": int(gold_chunks.numel()),
    }


def summarize(rows):
    layers = sorted({int(layer) for row in rows for layer in row["by_layer"]})
    out = []
    for task in TASKS:
        subset = [row for row in rows if row["task"] == task]
        by_layer = {}
        for layer in layers:
            hits = units = any_hits = any_units = 0
            recall_sum = 0.0
            for row in subset:
                item = row["by_layer"][str(layer)]
                hits += item["hits"]
                units += item["units"]
                recall_sum += item["recall_sum"]
                any_hits += item["any_head_hits"]
                any_units += item["queries"]
            by_layer[str(layer)] = {
                "head_hit_rate": (hits / units) if units else None,
                "chunk_recall": (recall_sum / units) if units else None,
                "any_head_hit_rate": (any_hits / any_units) if any_units else None,
                "units": units,
                "queries": any_units,
            }
        out.append({"task": task, "samples": len(subset), "by_layer": by_layer})
    return out


def main() -> None:
    training_args = parse_training_args(
        [
            "--config",
            "/Data/prefilling-dllm/train/configs/v2-noruler-1b.json",
            "--no_gradient_checkpointing",
        ]
    )
    apply_yarn(training_args, PHYSICAL)
    _set_seed(0)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model, tokenizer, plan = _build_model_and_tokenizer(training_args, device)
    configure_eval_trainables(model, training_args)
    n_loaded = load_trainables(
        model,
        Path("/Data/prefilling-dllm/train/outputs/v2-noruler-1b/step-5000"),
    )
    model.eval()
    print(
        json.dumps(
            {
                "loaded": n_loaded,
                "route_layers": list(plan.route_layers),
                "yarn": dict(training_args.model_rope_scaling or {}),
            }
        ),
        flush=True,
    )
    landmark_id = int(resolve_landmark_token_id(training_args, tokenizer, model))
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    slots = text_slot_budget_local(PHYSICAL, CHUNK)
    decoder = DreamRouteFastDLLM(
        model=model,
        mask_token_id=int(tokenizer.mask_token_id),
        threshold=0.9,
        bootstrap="confidence",
        use_cache=False,
    )

    captured: dict[int, torch.Tensor] = {}
    layer_box = {"id": None}
    import prefilling_v2.routing as routing

    original = routing.route_topk_g7

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        if layer_box["id"] is not None:
            captured[int(layer_box["id"])] = result[0].detach()
        return result

    routing.route_topk_g7 = wrapped
    handles = []
    for index, layer in enumerate(decoder._core().model.layers):
        def pre(_module, _args, _kwargs, index=index):
            layer_box["id"] = index

        handles.append(
            layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True)
        )

    text_to_physical = physical_text_positions(slots, CHUNK)
    rows = []
    try:
        for task in TASKS:
            synthesizer = RulerDenoisingSynthesizer(
                tokenizer, task_ids=(TASK_SYNTH_ID[task],)
            )
            for sample_index in range(N):
                prompt_ids, answer_tokens, evidence_logical = pack_with_evidence(
                    tokenizer, synthesizer, task, slots, sample_index
                )
                layout = build_generation_layout(
                    prompt_ids=prompt_ids,
                    answer_tokens=answer_tokens,
                    physical_length=PHYSICAL,
                    chunk_size=CHUNK,
                    mask_token_id=int(tokenizer.mask_token_id),
                    pad_token_id=int(pad_id),
                    landmark_token_id=landmark_id,
                    insert_landmarks=True,
                )
                captured.clear()
                decoder.prefill(
                    layout.input_ids[None].to(device),
                    layout.attention_mask[None].to(device),
                    layout.position_ids[None].to(device),
                    layout.landmark_positions.to(device),
                )
                if not captured:
                    raise RuntimeError("route hook captured no layers")
                physical = text_to_physical[evidence_logical.long()]
                gold_chunks = torch.unique(torch.div(physical, CHUNK, rounding_mode="floor"))
                dropped = remote_drop_mask(
                    layout.attention_mask[None], WINDOW, CHUNK
                )[0].bool()
                predictors = layout.predictor_positions
                by_layer = {}
                for layer, indices in captured.items():
                    by_layer[str(layer)] = score(
                        indices[0].cpu(),
                        predictors.cpu(),
                        gold_chunks.cpu(),
                        dropped.cpu(),
                    )
                record = {
                    "task": task,
                    "sample": sample_index,
                    "gold_chunks": [int(x) for x in gold_chunks.tolist()],
                    "predictors": [int(x) for x in predictors.tolist()],
                    "by_layer": by_layer,
                }
                rows.append(record)
                brief = {
                    layer: round(item["hits"] / item["units"], 3) if item["units"] else None
                    for layer, item in by_layer.items()
                }
                print(
                    json.dumps({"task": task, "sample": sample_index, "head_hit": brief}),
                    flush=True,
                )
    finally:
        for handle in handles:
            handle.remove()
        routing.route_topk_g7 = original

    summary = summarize(rows)
    out = Path("/Data/prefilling-dllm/train/logs/layer_gt_hit.json")
    out.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))
    print("SUMMARY")
    print(json.dumps(summary, indent=2), flush=True)


def text_slot_budget_local(physical_length: int, chunk_size: int) -> int:
    return (physical_length // chunk_size) * (chunk_size - 1)


if __name__ == "__main__":
    main()
