#!/usr/bin/env python3
"""Build answer-span QA jsonl from Long-Data-Collections NQ and BookSum.

NQ: real search questions over 10-200 Wikipedia passages. The target is the
annotated short answer only; the long answer and gold document id are
dropped. Distractor passages (never the gold one) are removed until the
sample fits the text window, and passage order is optionally shuffled so the
gold passage position is uniform.

BookSum: chapter text with a human-written summary. Summaries that would
lose their EOS under the 512-token answer cap are dropped.

Any NQ passage or BookSum chapter sharing a 20-word window with a LongBench
context is removed.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path

DOC_SPLIT = re.compile(r"\n(?=Document \[\d+\] \(Title: )")
DOC_HEAD = re.compile(r"^Document \[\d+\] \(Title: (.*?)\) ", re.S)
WORD = re.compile(r"\w+")
SHINGLE = 20


def read_zst_jsonl(path: Path):
    import zstandard

    with path.open("rb") as raw:
        reader = zstandard.ZstdDecompressor().stream_reader(raw)
        text = io.TextIOWrapper(reader, encoding="utf-8", newline="\n")
        buffer = ""
        while True:
            try:
                block = text.read(1 << 22)
            except (zstandard.ZstdError, UnicodeDecodeError, EOFError):
                break
            if not block:
                break
            buffer += block
            lines = buffer.split("\n")
            buffer = lines.pop()
            for line in lines:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        if buffer.strip():
            try:
                yield json.loads(buffer)
            except json.JSONDecodeError:
                pass


def shingles(text: str, stride: int = 1) -> set[int]:
    words = WORD.findall(text.lower())
    return {
        hash(tuple(words[start : start + SHINGLE]))
        for start in range(0, max(0, len(words) - SHINGLE + 1), stride)
    }


def longbench_shingles(root: Path) -> set[int]:
    found: set[int] = set()
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            found |= shingles(str(record.get("context", "")), stride=4)
    return found


def overlaps(text: str, index: set[int]) -> bool:
    return not shingles(text).isdisjoint(index)


def parse_nq(record: dict):
    prompt = str(record.get("prompt", ""))
    completion = str(record.get("completion", ""))
    answer = re.search(r"Answer: (.*)", completion)
    gold = re.search(r"Gold Document ID: (\d+)", completion)
    split = prompt.rfind("\n\nQuestion: ")
    if answer is None or gold is None or split < 0:
        return None
    question = prompt[split + len("\n\nQuestion: ") :].strip()
    body = prompt[:split]
    first = body.find("Document [")
    if first < 0:
        return None
    docs = []
    for piece in DOC_SPLIT.split(body[first:]):
        head = DOC_HEAD.match(piece)
        if head is None:
            return None
        docs.append((head.group(1).strip(), piece[head.end() :].strip()))
    gold_index = int(gold.group(1)) - 1
    answer_text = answer.group(1).strip()
    if not (0 <= gold_index < len(docs)) or not answer_text or not question:
        return None
    if answer_text.lower() not in docs[gold_index][1].lower():
        return None
    return question, answer_text, docs, gold_index


def render(docs: list[tuple[str, str]]) -> str:
    return "\n".join(
        f"Document [{index + 1}] (Title: {title}) {text}"
        for index, (title, text) in enumerate(docs)
    )


class Budget:
    def __init__(self, tokenizer, text_slots: int):
        self.tokenizer = tokenizer
        self.text_slots = int(text_slots)
        self.bos = 1 if tokenizer.bos_token_id is not None else 0

    def answer_len(self, answer: str) -> int:
        n = len(self.tokenizer(answer, add_special_tokens=False).input_ids)
        return n + (1 if self.tokenizer.eos_token_id is not None else 0)

    def context_budget(self, question: str, answer: str) -> int:
        question_ids = self.tokenizer(
            f"\n\nQuestion:\n{question}\n\nAnswer:\n", add_special_tokens=False
        ).input_ids
        return self.text_slots - self.bos - len(question_ids) - min(512, self.answer_len(answer))

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def counts(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self.tokenizer(texts, add_special_tokens=False).input_ids]


def build_nq(record, budget: Budget, index: set[int], rng: random.Random, shuffle: bool, stats: dict):
    parsed = parse_nq(record)
    if parsed is None:
        stats["nq_parse"] += 1
        return None
    question, answer, docs, gold = parsed
    stats["gold_rel_pos"].append(gold / max(1, len(docs) - 1))
    if overlaps(docs[gold][1], index):
        stats["nq_longbench_gold"] += 1
        return None
    kept = []
    for position, doc in enumerate(docs):
        if position != gold and overlaps(doc[1], index):
            stats["nq_longbench_distractor"] += 1
            continue
        kept.append((position == gold, doc))
    limit = budget.context_budget(question, answer)
    lengths = [
        n + 1
        for n in budget.counts(
            [f"Document [{i + 1}] (Title: {d[0]}) {d[1]}" for i, (_, d) in enumerate(kept)]
        )
    ]
    distractors = [i for i, (is_gold, _) in enumerate(kept) if not is_gold]
    rng.shuffle(distractors)
    drop = set()
    total = sum(lengths)
    while total > limit - 32 and distractors:
        victim = distractors.pop()
        drop.add(victim)
        total -= lengths[victim]
    kept = [item for i, item in enumerate(kept) if i not in drop]
    if shuffle:
        rng.shuffle(kept)
    while True:
        context = render([doc for _, doc in kept])
        if budget.count(context) <= limit:
            break
        victims = [i for i, (is_gold, _) in enumerate(kept) if not is_gold]
        if not victims:
            stats["nq_fit"] += 1
            return None
        kept.pop(rng.choice(victims))
    gold_after = next(i for i, (is_gold, _) in enumerate(kept) if is_gold)
    stats["gold_rel_pos_out"].append(gold_after / max(1, len(kept) - 1))
    stats["nq_docs_out"].append(len(kept))
    return {"context": context, "question": question, "answer": answer, "source": "nq"}


_WORKER: dict = {}


def _new_stats() -> dict:
    stats: dict = {
        key: 0
        for key in (
            "nq_seen", "nq_parse", "nq_longbench_gold", "nq_longbench_distractor", "nq_fit",
            "bs_seen", "bs_parse", "bs_long_summary", "bs_fit", "bs_longbench",
        )
    }
    stats.update(gold_rel_pos=[], gold_rel_pos_out=[], nq_docs_out=[])
    return stats


def _nq_job(job):
    number, record = job
    stats = _new_stats()
    rng = random.Random(_WORKER["seed"] * 1_000_003 + number)
    sample = build_nq(
        record, _WORKER["budget"], _WORKER["index"], rng, _WORKER["shuffle"], stats
    )
    return sample, stats


def _merge(total: dict, part: dict) -> None:
    for key, value in part.items():
        if isinstance(value, list):
            total[key].extend(value)
        else:
            total[key] += value


def build_booksum(record, budget: Budget, index: set[int], stats: dict):
    prompt = str(record.get("prompt", ""))
    summary = " ".join(str(record.get("completion", "")).split())
    split = prompt.rfind("\n\nQ: ")
    if split < 0 or not summary:
        stats["bs_parse"] += 1
        return None
    context = prompt[:split].strip()
    if context.startswith("Chapter:"):
        context = context[len("Chapter:") :].strip()
    question = prompt[split + len("\n\nQ: ") :].strip()
    if question.endswith("A:"):
        question = question[:-2].strip()
    if budget.answer_len(summary) > 512:
        stats["bs_long_summary"] += 1
        return None
    if budget.count(context) > budget.context_budget(question, summary):
        stats["bs_fit"] += 1
        return None
    if overlaps(context, index):
        stats["bs_longbench"] += 1
        return None
    return {"context": context, "question": question, "answer": summary, "source": "booksum"}


def quartiles(values: list[float]) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    return [round(ordered[int(q * (len(ordered) - 1))], 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nq", type=Path, nargs="+", required=True)
    parser.add_argument("--booksum", type=Path, nargs="+", required=True)
    parser.add_argument("--longbench", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nq-count", type=int, default=30000)
    parser.add_argument("--booksum-count", type=int, default=3000)
    parser.add_argument("--text-slots", type=int, default=16128)
    parser.add_argument("--shuffle-passages", action="store_true")
    parser.add_argument("--positions-only", action="store_true")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.positions_only:
        positions = []
        n = 0
        for path in args.nq:
            for record in read_zst_jsonl(path):
                n += 1
                parsed = parse_nq(record)
                if parsed is not None:
                    positions.append(parsed[3] / max(1, len(parsed[2]) - 1))
        buckets = [0] * 10
        for value in positions:
            buckets[min(9, int(value * 10))] += 1
        print(json.dumps({
            "records": n,
            "parsed": len(positions),
            "gold_rel_pos_quantiles": quartiles(positions),
            "gold_rel_pos_deciles": [round(b / max(1, len(positions)), 3) for b in buckets],
        }, indent=2))
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    budget = Budget(tokenizer, args.text_slots)
    index = longbench_shingles(args.longbench)
    rng = random.Random(args.seed)
    stats = _new_stats()

    nq_records = []
    for path in args.nq:
        nq_records.extend(read_zst_jsonl(path))
    rng.shuffle(nq_records)
    _WORKER.update(budget=budget, index=index, shuffle=args.shuffle_passages, seed=args.seed)
    nq_out = []
    import multiprocessing

    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for sample, part in pool.imap(_nq_job, enumerate(nq_records), chunksize=8):
            stats["nq_seen"] += 1
            _merge(stats, part)
            if sample is not None:
                nq_out.append(sample)
            if len(nq_out) >= args.nq_count:
                pool.terminate()
                break
    del nq_records

    bs_records = []
    for path in args.booksum:
        bs_records.extend(read_zst_jsonl(path))
    bs_records.sort(key=lambda item: -len(str(item.get("prompt", ""))))
    bs_out = []
    for record in bs_records:
        if len(bs_out) >= args.booksum_count:
            break
        stats["bs_seen"] += 1
        sample = build_booksum(record, budget, index, stats)
        if sample is not None:
            bs_out.append(sample)

    rows = nq_out + bs_out
    rng.shuffle(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for number, row in enumerate(rows):
            row["id"] = f"{row['source']}-{number}"
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {key: value for key, value in stats.items() if not isinstance(value, list)}
    summary["gold_rel_pos_source_quantiles"] = quartiles(stats["gold_rel_pos"])
    summary["gold_rel_pos_output_quantiles"] = quartiles(stats["gold_rel_pos_out"])
    summary["nq_docs_out_quantiles"] = quartiles(stats["nq_docs_out"])
    summary["nq_kept"] = len(nq_out)
    summary["booksum_kept"] = len(bs_out)
    summary["longbench_shingles"] = len(index)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
