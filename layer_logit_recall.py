#!/usr/bin/env python3
"""Compare summary routing with token-logit log-sum-exp routing.

Same post-softmax, same max-over-group, same top-32. The logit score is the
routing query's logsumexp over content keys in the chunk. Recall is the
fraction of KV heads whose selection contains a remote gold chunk.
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
import math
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
N = 32


def exact_chunk_lse(q, k, valid, chunk_size):
    """q [Q,Hkv,G,D], k [N,Hkv,D]. Landmark slots are excluded."""
    n, h, d = k.shape
    body = valid.bool() & (torch.arange(n, device=k.device) % chunk_size != chunk_size - 1)
    scores = torch.einsum("qhgd,nhd->qhgn", q.float(), k.float()) / math.sqrt(d)
    scores = scores.masked_fill(~body[None, None, None], float("-inf"))
    return torch.logsumexp(scores.reshape(*q.shape[:3], n // chunk_size, chunk_size), -1)


def group_priority(z, local, dropped):
    total = torch.logaddexp(local.float(), torch.logsumexp(z, -1))
    scores = z - total[..., None]
    return scores.amax(2).masked_fill(dropped[:, None], float("-inf"))


def top_indices(priority, topk):
    value, index = priority.topk(min(topk, priority.shape[-1]), dim=-1)
    return index.masked_fill(~torch.isfinite(value), -1)
PHYSICAL = 16384
CHUNK = 64


def pack_with_evidence(tokenizer, synthesizer, task, slots, sample_index):
    base = haystack_token_ids(tokenizer, None, slots)
    vocab = max(int(getattr(tokenizer, "vocab_size", 1) or 1), 1)
    base[0] = (int(base[0]) + int(sample_index) * 1315423911) % vocab
    clean, target_mask, evidence = synthesizer.synthesize_with_evidence(
        torch.as_tensor(base, dtype=torch.long),
        task_id=TASK_SYNTH_ID[task],
    )
    answer_idx = target_mask.nonzero(as_tuple=False).flatten()
    answer_start = int(answer_idx[0].item())
    prompt_ids = clean[:answer_start].tolist()
    answer_tokens = padded_answer_tokens(int(clean.shape[0] - answer_start), 32)
    evidence_logical = evidence[:answer_start].nonzero(as_tuple=False).flatten()
    return prompt_ids, answer_tokens, evidence_logical


def score(indices, gold_chunks, dropped_rows):
    """indices [Q,Hkv,K], gold [G], dropped_rows [Q,C] bool."""
    hits = units = any_hits = 0
    recall_sum = 0.0
    overlap_sum = 0.0
    overlap_units = 0
    queries = 0
    for row in range(indices.shape[0]):
        remote = gold_chunks[~dropped_rows[row, gold_chunks].bool()]
        if remote.numel() == 0:
            continue
        queries += 1
        remote_set = {int(x) for x in remote.tolist()}
        query_hit = False
        for head in range(indices.shape[1]):
            chosen = {int(x) for x in indices[row, head].tolist() if int(x) >= 0}
            overlap = chosen & remote_set
            units += 1
            hits += int(bool(overlap))
            recall_sum += len(overlap) / len(remote_set)
            query_hit = query_hit or bool(overlap)
        any_hits += int(query_hit)
    return {
        "hits": hits,
        "units": units,
        "recall_sum": recall_sum,
        "any_head_hits": any_hits,
        "queries": queries,
    }


def selection_overlap(native, logit):
    total = 0.0
    count = 0
    for row in range(native.shape[0]):
        for head in range(native.shape[1]):
            a = {int(x) for x in native[row, head].tolist() if int(x) >= 0}
            b = {int(x) for x in logit[row, head].tolist() if int(x) >= 0}
            union = a | b
            total += (len(a & b) / len(union)) if union else 1.0
            count += 1
    return total, count


def accumulate(bucket, item):
    for key in ("hits", "units", "any_head_hits", "queries"):
        bucket[key] += item[key]
    bucket["recall_sum"] += item["recall_sum"]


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
    load_trainables(
        model, Path("/Data/prefilling-dllm/train/outputs/v2-noruler-1b/step-5000")
    )
    model.eval()
    landmark_id = int(resolve_landmark_token_id(training_args, tokenizer, model))
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    slots = (PHYSICAL // CHUNK) * (CHUNK - 1)
    decoder = DreamRouteFastDLLM(
        model=model,
        mask_token_id=int(tokenizer.mask_token_id),
        threshold=0.9,
        bootstrap="confidence",
        use_cache=False,
    )

    import prefilling_v2.routing as routing

    original_route = routing.route_topk_g7
    original_selected = routing.selected_attention_g7
    layer_box = {"id": None}
    predictors = {"pos": None}
    captured = {}

    def wrapped_route(*args, **kwargs):
        result = original_route(*args, **kwargs)
        layer = layer_box["id"]
        rows = predictors["pos"]
        if layer is None or rows is None:
            return result
        _q, _lmks, local, _prior, dropped = args[:5]
        captured[int(layer)] = {
            "native": result[0][0, rows].detach(),
            "local": local[0, rows].detach(),
            "dropped": dropped[0, rows].detach().bool(),
            "h": _lmks.shape[2],
            "g": _lmks.shape[3],
            "d": _lmks.shape[-1],
        }
        return result

    def wrapped_selected(*args, **kwargs):
        q, k, _v, _weights, _indices, valid, size = args[:7]
        layer = layer_box["id"]
        info = captured.get(int(layer)) if layer is not None else None
        if info is not None and "logit" not in info:
            rows = predictors["pos"]
            query = q[0, rows].reshape(rows.numel(), info["h"], info["g"], info["d"])
            exact = exact_chunk_lse(query, k[0], valid[0], size)
            priority = group_priority(exact, info["local"], info["dropped"])
            info["logit"] = top_indices(priority, info["native"].shape[-1]).detach()
        return original_selected(*args, **kwargs)

    routing.route_topk_g7 = wrapped_route
    routing.selected_attention_g7 = wrapped_selected
    handles = []
    for index, layer in enumerate(decoder._core().model.layers):
        def pre(_module, _args, _kwargs, index=index):
            layer_box["id"] = index

        handles.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))

    text_to_physical = physical_text_positions(slots, CHUNK)
    totals = {
        task: {
            str(layer): {
                "summary": {"hits": 0, "units": 0, "recall_sum": 0.0, "any_head_hits": 0, "queries": 0},
                "logit": {"hits": 0, "units": 0, "recall_sum": 0.0, "any_head_hits": 0, "queries": 0},
                "jaccard_sum": 0.0,
                "jaccard_count": 0,
            }
            for layer in plan.route_layers
        }
        for task in TASKS
    }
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
                rows = layout.predictor_positions.to(device)
                predictors["pos"] = rows
                captured.clear()
                decoder.prefill(
                    layout.input_ids[None].to(device),
                    layout.attention_mask[None].to(device),
                    layout.position_ids[None].to(device),
                    layout.landmark_positions.to(device),
                )
                physical = text_to_physical[evidence_logical.long()]
                gold = torch.unique(torch.div(physical, CHUNK, rounding_mode="floor"))
                brief = {}
                for layer, info in captured.items():
                    if "logit" not in info:
                        raise RuntimeError(f"layer {layer} did not score logits")
                    native = score(info["native"].cpu(), gold, info["dropped"].cpu())
                    logit = score(info["logit"].cpu(), gold, info["dropped"].cpu())
                    jacc, jn = selection_overlap(info["native"].cpu(), info["logit"].cpu())
                    bucket = totals[task][str(layer)]
                    accumulate(bucket["summary"], native)
                    accumulate(bucket["logit"], logit)
                    bucket["jaccard_sum"] += jacc
                    bucket["jaccard_count"] += jn
                    brief[str(layer)] = [
                        round(native["hits"] / native["units"], 3) if native["units"] else None,
                        round(logit["hits"] / logit["units"], 3) if logit["units"] else None,
                    ]
                print(json.dumps({"task": task, "sample": sample_index, "summary_logit": brief}), flush=True)
    finally:
        for handle in handles:
            handle.remove()
        routing.route_topk_g7 = original_route
        routing.selected_attention_g7 = original_selected

    summary = []
    for task in TASKS:
        by_layer = {}
        for layer, bucket in totals[task].items():
            def rate(part):
                units = part["units"]
                return {
                    "head_hit_rate": (part["hits"] / units) if units else None,
                    "chunk_recall": (part["recall_sum"] / units) if units else None,
                    "any_head_hit_rate": (part["any_head_hits"] / part["queries"]) if part["queries"] else None,
                }
            by_layer[layer] = {
                "summary": rate(bucket["summary"]),
                "logit": rate(bucket["logit"]),
                "selection_jaccard": (
                    bucket["jaccard_sum"] / bucket["jaccard_count"]
                    if bucket["jaccard_count"]
                    else None
                ),
            }
        summary.append({"task": task, "by_layer": by_layer})
    path = Path("/Data/prefilling-dllm/train/logs/layer_logit_recall.json")
    path.write_text(json.dumps(summary, indent=2))
    print("SUMMARY")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
