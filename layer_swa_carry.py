#!/usr/bin/env python3
"""More RULER samples, plus whether the SWA blocks between route layers
drop a retrieved gold chunk from the predictor hidden state.

Head hit matches the earlier table: a KV head whose top-32 contains a gold
chunk outside the route-local window. Carry is the cosine between that
predictor and the mean gold-token hidden state, measured at the route-layer
output and again after the next three SWA blocks.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/Data/prefilling-dllm/train")
os.chdir("/Data/prefilling-dllm/train")

from prefilling_v2.fastdllm_v1 import DreamRouteFastDLLM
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
from prefilling_v2.kernel_utils import remote_drop_mask


TASKS = ("ruler_sn", "ruler_mkmq", "ruler_vt")
N = 32
PHYSICAL = 16384
CHUNK = 64
WINDOW = 256
SWA = 1280
ROUTES = (3, 7, 11, 15, 19, 23, 27)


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


def head_and_query_hits(indices, gold_chunks, dropped):
    """indices [Q,Hkv,K]. Returns head hits/units/recall and per-query any-head hit."""
    hits = units = 0
    recall_sum = 0.0
    query_hit = []
    eligible = []
    for row in range(indices.shape[0]):
        remote = gold_chunks[~dropped[row, gold_chunks].bool()]
        if remote.numel() == 0:
            query_hit.append(False)
            eligible.append(False)
            continue
        eligible.append(True)
        remote_set = {int(x) for x in remote.tolist()}
        any_hit = False
        for head in range(indices.shape[1]):
            chosen = {int(x) for x in indices[row, head].tolist() if int(x) >= 0}
            overlap = chosen & remote_set
            units += 1
            hits += int(bool(overlap))
            recall_sum += len(overlap) / len(remote_set)
            any_hit = any_hit or bool(overlap)
        query_hit.append(any_hit)
    return hits, units, recall_sum, query_hit, eligible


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
    print(json.dumps({"route_layers": list(plan.route_layers), "n": N}), flush=True)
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
    layer_box = {"id": None}
    predictors = {"pos": None}
    captured = {}

    def wrapped_route(*args, **kwargs):
        result = original_route(*args, **kwargs)
        layer = layer_box["id"]
        rows = predictors["pos"]
        if layer is not None and rows is not None:
            captured[int(layer)] = result[0][0, rows].detach()
        return result

    routing.route_topk_g7 = wrapped_route
    cos_box = {}
    handles = []
    core_layers = decoder._core().model.layers
    for index, layer in enumerate(core_layers):
        def pre(_module, _args, _kwargs, index=index):
            layer_box["id"] = index

        handles.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))

        def post(_module, _args, output, index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            rows = predictors["pos"]
            gold = predictors["gold"]
            if rows is None or gold is None or gold.numel() == 0:
                return
            pred = hidden[0, rows].float()
            gold_vec = F.normalize(hidden[0, gold].float().mean(0), dim=0)
            pred_n = F.normalize(pred, dim=-1)
            cos_box[index] = (pred_n * gold_vec).sum(-1).detach()

        handles.append(layer.register_forward_hook(post))

    text_to_physical = physical_text_positions(slots, CHUNK)
    totals = {
        task: {
            layer: {"hits": 0, "units": 0, "recall_sum": 0.0, "any_hits": 0, "queries": 0}
            for layer in ROUTES
        }
        for task in TASKS
    }
    # carry[task][route][hit|miss|far] -> lists of (cos_at_route, cos_after_swa)
    carry = {
        task: {layer: {"hit": [], "miss": [], "far_hit": [], "far_miss": []} for layer in ROUTES if layer != 27}
        for task in TASKS
    }
    transitions = {
        task: {layer: {"hit_stay": 0, "hit_drop": 0, "miss_gain": 0, "miss_stay": 0} for layer in ROUTES[:-1]}
        for task in TASKS
    }
    distance_counts = {task: {"beyond_swa": 0, "inside_swa": 0, "queries": 0} for task in TASKS}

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
                physical = text_to_physical[evidence_logical.long()].to(device)
                gold_chunks = torch.unique(torch.div(physical.cpu(), CHUNK, rounding_mode="floor"))
                predictors["pos"] = rows
                predictors["gold"] = physical
                captured.clear()
                cos_box.clear()
                decoder.prefill(
                    layout.input_ids[None].to(device),
                    layout.attention_mask[None].to(device),
                    layout.position_ids[None].to(device),
                    layout.landmark_positions.to(device),
                )
                dropped = remote_drop_mask(
                    layout.attention_mask[None].to(device), WINDOW, CHUNK
                )[0].bool()
                query_hit = {}
                brief = {}
                for layer in ROUTES:
                    hits, units, recall_sum, qhit, eligible = head_and_query_hits(
                        captured[layer].cpu(), gold_chunks, dropped[rows.cpu(), :].cpu()
                    )
                    bucket = totals[task][layer]
                    bucket["hits"] += hits
                    bucket["units"] += units
                    bucket["recall_sum"] += recall_sum
                    bucket["any_hits"] += sum(h for h, ok in zip(qhit, eligible) if ok)
                    bucket["queries"] += sum(eligible)
                    query_hit[layer] = (qhit, eligible)
                    brief[str(layer)] = round(hits / units, 3) if units else None
                gold_cpu = physical.cpu()
                pred_cpu = rows.cpu()
                min_dist = (pred_cpu[:, None] - gold_cpu[None, :]).abs().min(-1).values
                _, eligible0 = query_hit[ROUTES[0]]
                for i, ok in enumerate(eligible0):
                    if not ok:
                        continue
                    distance_counts[task]["queries"] += 1
                    distance_counts[task]["beyond_swa" if int(min_dist[i]) > SWA else "inside_swa"] += 1
                for layer, nxt in zip(ROUTES[:-1], ROUTES[1:]):
                    qhit, eligible = query_hit[layer]
                    nhit, _ = query_hit[nxt]
                    cos_now = cos_box[layer].cpu()
                    cos_after = cos_box[layer + 3].cpu()
                    for i, (hit, ok, stay) in enumerate(zip(qhit, eligible, nhit)):
                        if not ok:
                            continue
                        far = int(min_dist[i]) > SWA
                        pair = (float(cos_now[i]), float(cos_after[i]))
                        key = "hit" if hit else "miss"
                        carry[task][layer][key].append(pair)
                        if far:
                            carry[task][layer]["far_" + key].append(pair)
                        cell = transitions[task][layer]
                        if hit and stay:
                            cell["hit_stay"] += 1
                        elif hit and not stay:
                            cell["hit_drop"] += 1
                        elif (not hit) and stay:
                            cell["miss_gain"] += 1
                        else:
                            cell["miss_stay"] += 1
                print(json.dumps({"task": task, "sample": sample_index, "head_hit": brief}), flush=True)
    finally:
        for handle in handles:
            handle.remove()
        routing.route_topk_g7 = original_route

    def mean_pair(pairs):
        if not pairs:
            return None
        now = sum(a for a, _ in pairs) / len(pairs)
        after = sum(b for _, b in pairs) / len(pairs)
        return {"n": len(pairs), "cos_at_route": now, "cos_after_swa": after, "drop": now - after}

    summary = {"hit_rate": {}, "carry": {}, "transition": {}, "distance": distance_counts}
    for task in TASKS:
        summary["hit_rate"][task] = {}
        for layer, bucket in totals[task].items():
            units = bucket["units"]
            summary["hit_rate"][task][str(layer)] = {
                "head_hit_rate": bucket["hits"] / units if units else None,
                "chunk_recall": bucket["recall_sum"] / units if units else None,
                "any_head_hit_rate": bucket["any_hits"] / bucket["queries"] if bucket["queries"] else None,
                "queries": bucket["queries"],
            }
        summary["carry"][task] = {}
        for layer, groups in carry[task].items():
            summary["carry"][task][str(layer)] = {name: mean_pair(pairs) for name, pairs in groups.items()}
        summary["transition"][task] = {}
        for layer, cell in transitions[task].items():
            hit_n = cell["hit_stay"] + cell["hit_drop"]
            miss_n = cell["miss_gain"] + cell["miss_stay"]
            summary["transition"][task][str(layer)] = {
                **cell,
                "stay_given_hit": cell["hit_stay"] / hit_n if hit_n else None,
                "gain_given_miss": cell["miss_gain"] / miss_n if miss_n else None,
            }
    path = Path("/Data/prefilling-dllm/train/logs/layer_swa_carry.json")
    path.write_text(json.dumps(summary, indent=2))
    print("SUMMARY")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
