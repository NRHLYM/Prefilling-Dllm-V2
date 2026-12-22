#!/usr/bin/env python3
"""Turn LongAlign chat records into answer-span QA jsonl.

The user message is a long document followed by the question. The assistant
message is the answer. Samples whose document matches a LongBench test
context, and samples whose question plus answer cannot fit in the text
window, are dropped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def split_user(text: str) -> tuple[str, str] | None:
    parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(parts) < 2:
        return None
    question = parts[-1]
    if len(question) > 2000 or len(question) < 8:
        return None
    context = "\n\n".join(parts[:-1]).strip()
    if len(context) < 200:
        return None
    return context, question


def longbench_fingerprints(data_root: Path) -> set[str]:
    found: set[str] = set()
    for path in sorted(data_root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            context = str(record.get("context", ""))
            norm = " ".join(context.split())
            if len(norm) < 200:
                continue
            found.add(hashlib.sha1(norm.encode()).hexdigest())
            found.add(hashlib.sha1(norm[:2000].encode()).hexdigest())
    return found


def leaked(context: str, fingerprints: set[str]) -> bool:
    norm = " ".join(context.split())
    if len(norm) < 200:
        return False
    return (
        hashlib.sha1(norm.encode()).hexdigest() in fingerprints
        or hashlib.sha1(norm[:2000].encode()).hexdigest() in fingerprints
    )


def fits(tokenizer, context: str, question: str, answer: str, text_slots: int) -> bool:
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
    if tokenizer.eos_token_id is not None:
        answer_ids = answer_ids + [int(tokenizer.eos_token_id)]
    answer_ids = answer_ids[:512]
    question_ids = tokenizer(
        f"\n\nQuestion:\n{question}\n\nAnswer:\n",
        add_special_tokens=False,
    ).input_ids
    bos = 1 if tokenizer.bos_token_id is not None else 0
    return bos + len(question_ids) + len(answer_ids) <= text_slots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--longbench", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text-slots", type=int, default=16128)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    fingerprints = longbench_fingerprints(args.longbench)
    kept = dropped = 0
    reasons = {"split": 0, "empty_answer": 0, "longbench": 0, "fit": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.source.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as out:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages") or []
            roles = {item.get("role"): item.get("content", "") for item in messages}
            split = split_user(str(roles.get("user", "")))
            answer = " ".join(str(roles.get("assistant", "")).split())
            if split is None:
                reasons["split"] += 1
                dropped += 1
                continue
            if len(answer) < 1:
                reasons["empty_answer"] += 1
                dropped += 1
                continue
            context, question = split
            if leaked(context, fingerprints):
                reasons["longbench"] += 1
                dropped += 1
                continue
            if not fits(tokenizer, context, question, answer, args.text_slots):
                reasons["fit"] += 1
                dropped += 1
                continue
            out.write(json.dumps({
                "id": record.get("id"),
                "context": context,
                "question": question,
                "answer": answer,
            }, ensure_ascii=False) + "\n")
            kept += 1
    print(json.dumps({"kept": kept, "dropped": dropped, **reasons}, indent=2))


if __name__ == "__main__":
    main()
