#!/usr/bin/env python3
"""Score chunks with the final lm_head logits at predictor positions.

For predictor row i and content position j, the token score is
logits[i, input_ids[j]]. A chunk score is the logsumexp of its content
tokens. Landmark slots and invalid positions are excluded. Chunks inside
the radius-256 route window are dropped, then top-32 is compared with the
native layer-27 summary selection on the same forward.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/Data/prefilling-dllm/train")
os.chdir("/Data/prefilling-dllm/train")

from prefilling_v2.data import RulerDenoisingSynthesizer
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
PHYSICAL = 16384
CHUNK = 64
TOPK = 32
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
    answer_start = int(answer_idx[0].item())
    prompt_ids = clean[:answer_start].tolist()
    answer_tokens = padded_answer_tokens(int(clean.shape[0] - answer_start), 32)
    evidence_logical = evidence[:answer_start].nonzero(as_tuple=False).flatten()
    return prompt_ids, answer_tokens, evidence_logical


def empty():
    return {"hits": 0, "units": 0, "recall_sum": 0.0, "queries": 0}


def score_one(indices, gold_chunks, dropped_rows):
    """indices [Q, K], dropped_rows [Q, C] bool."""
    hits = units = 0
    recall_sum = 0.0
    queries = 0
    for row in range(indices.shape[0]):
        remote = gold_chunks[~dropped_rows[row, gold_chunks].bool()]
        if remote.numel() == 0:
            continue
        queries += 1
        remote_set = {int(x) for x in remote.tolist()}
        chosen = {int(x) for x in indices[row].tolist() if int(x) >= 0}
        overlap = chosen & remote_set
        units += 1
        hits += int(bool(overlap))
        recall_sum += len(overlap) / len(remote_set)
    return {"hits": hits, "units": units, "recall_sum": recall_sum, "queries": queries}


def score_heads(indices, gold_chunks, dropped_rows):
    """indices [Q, H, K]."""
    hits = units = 0
    recall_sum = 0.0
    queries = 0
    for row in range(indices.shape[0]):
        remote = gold_chunks[~dropped_rows[row, gold_chunks].bool()]
        if remote.numel() == 0:
            continue
        queries += 1
        remote_set = {int(x) for x in remote.tolist()}
        for head in range(indices.shape[1]):
            chosen = {int(x) for x in indices[row, head].tolist() if int(x) >= 0}
            overlap = chosen & remote_set
            units += 1
            hits += int(bool(overlap))
            recall_sum += len(overlap) / len(remote_set)
    return {"hits": hits, "units": units, "recall_sum": recall_sum, "queries": queries}


def add(bucket, item):
    for key in ("hits", "units", "queries"):
        bucket[key] += item[key]
    bucket["recall_sum"] += item["recall_sum"]


def chunk_scores(row_logits, token_ids, valid):
    """row_logits [Q, V], token_ids [L], valid [L]."""
    length = token_ids.numel()
    body = valid.bool() & ((torch.arange(length, device=token_ids.device) % CHUNK) != CHUNK - 1)
    gathered = row_logits.gather(1, token_ids.view(1, length).expand(row_logits.shape[0], -1))
    gathered = gathered.masked_fill(~body.view(1, length), float("-inf"))
    return torch.logsumexp(gathered.float().reshape(row_logits.shape[0], -1, CHUNK), dim=-1)


def top_chunks(scores, dropped):
    priority = scores.masked_fill(dropped, float("-inf"))
    value, index = priority.topk(min(TOPK, priority.shape[-1]), dim=-1)
    return index.masked_fill(~torch.isfinite(value), -1)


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
    last_layer = len(decoder._core().model.layers) - 1

    import prefilling_v2.routing as routing

    original_route = routing.route_topk_g7
    layer_box = {"id": None}
    predictors = {"pos": None}
    native_box = {}

    def wrapped_route(*args, **kwargs):
        result = original_route(*args, **kwargs)
        layer = layer_box["id"]
        rows = predictors["pos"]
        if layer == last_layer and rows is not None:
            native_box["indices"] = result[0][0, rows].detach()
        return result

    routing.route_topk_g7 = wrapped_route
    handles = []
    for index, layer in enumerate(decoder._core().model.layers):
        def pre(_module, _args, _kwargs, index=index):
            layer_box["id"] = index

        handles.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))

    text_to_physical = physical_text_positions(slots, CHUNK)
    totals = {
        task: {"output": empty(), "summary27": empty()}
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
                native_box.clear()
                input_ids = layout.input_ids[None].to(device)
                attention_mask = layout.attention_mask[None].to(device)
                with torch.inference_mode():
                    prefill = decoder.prefill(
                        input_ids,
                        attention_mask,
                        layout.position_ids[None].to(device),
                        layout.landmark_positions.to(device),
                    )
                    row_logits = prefill.logits[0].index_select(0, rows)
                    del prefill
                if "indices" not in native_box:
                    raise RuntimeError("last route layer did not record a selection")
                scores = chunk_scores(row_logits, input_ids[0], attention_mask[0])
                del row_logits
                dropped = remote_drop_mask(attention_mask, WINDOW, CHUNK)[0, rows].bool()
                chosen = top_chunks(scores, dropped).cpu()
                del scores
                physical = text_to_physical[evidence_logical.long()]
                gold = torch.unique(torch.div(physical, CHUNK, rounding_mode="floor"))
                output_item = score_one(chosen, gold, dropped.cpu())
                summary_item = score_heads(native_box["indices"].cpu(), gold, dropped.cpu())
                add(totals[task]["output"], output_item)
                add(totals[task]["summary27"], summary_item)
                print(
                    json.dumps(
                        {
                            "task": task,
                            "sample": sample_index,
                            "output_hit": output_item["hits"],
                            "output_n": output_item["queries"],
                            "summary_hit": summary_item["hits"],
                            "summary_n": summary_item["units"],
                        }
                    ),
                    flush=True,
                )
                torch.cuda.empty_cache()
    finally:
        for handle in handles:
            handle.remove()
        routing.route_topk_g7 = original_route

    def rate(part):
        units = part["units"]
        return {
            "hit_rate": (part["hits"] / units) if units else None,
            "chunk_recall": (part["recall_sum"] / units) if units else None,
            "queries": part["queries"],
            "units": units,
        }

    summary = [
        {
            "task": task,
            "final_output_logit": rate(totals[task]["output"]),
            "layer27_summary": rate(totals[task]["summary27"]),
        }
        for task in TASKS
    ]
    path = Path("/Data/prefilling-dllm/train/logs/layer_output_logit_recall.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    print("SUMMARY")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
