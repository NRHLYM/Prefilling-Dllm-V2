#!/usr/bin/env python3
"""Answer-span chunk recall on LongBench QA, using final lm_head logits.

Gold is the prompt chunk that still contains the answer string after the
same head-tail truncation used in evaluation. The score is logsumexp of
logits[predictor, token_id] over the 63 content tokens. Layer-27 summary
top-32 is recorded on the same forward.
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
    LONGBENCH_TASK_MAX_NEW_TOKENS,
    build_generation_layout,
    physical_text_positions,
    truncate_prompt_parts,
)
from prefilling_v2.train_fulltext import (
    _build_model_and_tokenizer,
    _set_seed,
    parse_args as parse_training_args,
    resolve_landmark_token_id,
)
from scripts.prefilling_v2.eval_longbench_mfen import (
    configure_eval_trainables,
    load_trainables,
    prompt_parts,
)


TASKS = (
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "triviaqa",
)
N = 8
PHYSICAL = 16384
CHUNK = 64
TOPK = 32
WINDOW = 256
DATA = Path("/Data/prefilling-dllm/train/data/LongBench")


def _kept_index(token_index: int, raw_len: int, head: int, tail: int) -> int | None:
    if token_index < head:
        return token_index
    tail_start = raw_len - tail
    if tail and token_index >= tail_start:
        return head + (token_index - tail_start)
    return None


def locate_evidence(tokenizer, context: str, answers: list[str], metadata: dict) -> list[int]:
    raw_len = int(metadata["raw_context_tokens"])
    head = int(metadata["context_head_tokens"])
    tail = int(metadata["context_tail_tokens"])
    context_start = int(metadata["query_start_token"]) - head - tail
    positions: list[int] = []
    seen: set[int] = set()
    haystack = context.lower()
    for answer in answers:
        needle = " ".join(str(answer).split())
        if len(needle) < 2:
            continue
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
            for token_index in range(token_start, token_end):
                mapped = _kept_index(token_index, raw_len, head, tail)
                if mapped is None:
                    continue
                position = context_start + mapped
                if position not in seen:
                    seen.add(position)
                    positions.append(position)
            found += 1
            start = at + max(len(needle), 1)
    return positions


def empty():
    return {"hits": 0, "units": 0, "recall_sum": 0.0, "queries": 0}


def score_one(indices, gold_chunks, dropped_rows):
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
    length = token_ids.numel()
    body = valid.bool() & ((torch.arange(length, device=token_ids.device) % CHUNK) != CHUNK - 1)
    gathered = row_logits.gather(1, token_ids.view(1, length).expand(row_logits.shape[0], -1))
    gathered = gathered.masked_fill(~body.view(1, length), float("-inf"))
    return torch.logsumexp(gathered.float().reshape(row_logits.shape[0], -1, CHUNK), dim=-1)


def top_chunks(scores, dropped):
    priority = scores.masked_fill(dropped, float("-inf"))
    value, index = priority.topk(min(TOPK, priority.shape[-1]), dim=-1)
    return index.masked_fill(~torch.isfinite(value), -1)


def rate(part):
    units = part["units"]
    return {
        "hit_rate": (part["hits"] / units) if units else None,
        "chunk_recall": (part["recall_sum"] / units) if units else None,
        "queries": part["queries"],
        "units": units,
    }


def main() -> None:
    training_args = parse_training_args(
        [
            "--config",
            "/Data/prefilling-dllm/train/configs/v2-noruler-1b.json",
            "--no_gradient_checkpointing",
        ]
    )
    from scripts.from_dense16k.eval_ruler import apply_yarn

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
    templates = json.loads((DATA / "config" / "dataset2prompt.json").read_text())

    import prefilling_v2.routing as routing

    original_route = routing.route_topk_g7
    layer_box = {"id": None}
    predictors = {"pos": None}
    native_box = {}

    def wrapped_route(*args, **kwargs):
        result = original_route(*args, **kwargs)
        if layer_box["id"] == last_layer and predictors["pos"] is not None:
            native_box["indices"] = result[0][0, predictors["pos"]].detach()
        return result

    routing.route_topk_g7 = wrapped_route
    handles = []
    for index, layer in enumerate(decoder._core().model.layers):
        def pre(_module, _args, _kwargs, index=index):
            layer_box["id"] = index

        handles.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))

    text_to_physical = physical_text_positions(slots, CHUNK)
    summary = []
    try:
        for task in TASKS:
            answer_tokens = LONGBENCH_TASK_MAX_NEW_TOKENS[task]
            max_prompt = slots - answer_tokens
            examples = [
                json.loads(line)
                for line in (DATA / "data" / f"{task}.jsonl").read_text().splitlines()
                if line.strip()
            ]
            template = templates[task]
            totals = {"output": empty(), "summary27": empty()}
            used = skipped = 0
            for index, example in enumerate(examples):
                if used >= N:
                    break
                prefix, context, query = prompt_parts(template, example)
                prompt_ids, metadata = truncate_prompt_parts(
                    prefix_ids=tokenizer(prefix, add_special_tokens=False).input_ids,
                    context_ids=tokenizer(context, add_special_tokens=False).input_ids,
                    query_ids=tokenizer(query, add_special_tokens=False).input_ids,
                    max_prompt_tokens=max_prompt,
                    bos_token_id=tokenizer.bos_token_id,
                )
                answers = [str(answer) for answer in example.get("answers", [])]
                evidence = locate_evidence(tokenizer, context, answers, metadata)
                evidence = [pos for pos in evidence if 0 <= pos < len(prompt_ids)]
                if not evidence:
                    skipped += 1
                    continue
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
                physical = text_to_physical[torch.tensor(evidence, dtype=torch.long)]
                gold = torch.unique(torch.div(physical, CHUNK, rounding_mode="floor"))
                output_item = score_one(chosen, gold, dropped.cpu())
                summary_item = score_heads(native_box["indices"].cpu(), gold, dropped.cpu())
                if output_item["queries"] == 0:
                    skipped += 1
                    continue
                add(totals["output"], output_item)
                add(totals["summary27"], summary_item)
                used += 1
                print(
                    json.dumps(
                        {
                            "task": task,
                            "index": index,
                            "output_hit": output_item["hits"],
                            "output_n": output_item["queries"],
                            "summary_hit": summary_item["hits"],
                            "summary_n": summary_item["units"],
                            "gold_chunks": int(gold.numel()),
                        }
                    ),
                    flush=True,
                )
                torch.cuda.empty_cache()
            row = {
                "task": task,
                "used": used,
                "skipped_no_remote_span": skipped,
                "final_output_logit": rate(totals["output"]),
                "layer27_summary": rate(totals["summary27"]),
            }
            summary.append(row)
            print("TASK " + json.dumps(row), flush=True)
    finally:
        for handle in handles:
            handle.remove()
        routing.route_topk_g7 = original_route

    path = Path("/Data/prefilling-dllm/train/logs/longbench_output_logit_recall.json")
    path.write_text(json.dumps(summary, indent=2))
    print("SUMMARY")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
