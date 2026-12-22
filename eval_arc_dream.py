"""ARC-Challenge on the step-5000 Dream route checkpoint.

The questions match the earlier Qwen run: ARC-Challenge test, a fixed 25-shot
prefix, answer text as the continuation. Dream is a masked diffusion model, so
the score is the log-probability of the answer tokens at those positions while
the answer span is masked. That is the prediction this checkpoint was trained
to make.

The loop is the training-free wrapper from arXiv:2605.23872. The mid four
layers of the 28-layer stack are [12, 15]. Block-mode, K=3.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/Data/prefilling-dllm/train")
os.chdir("/Data/prefilling-dllm/train")

from prefilling_v2.train_fulltext import (  # noqa: E402
    _build_model_and_tokenizer,
    _set_seed,
    parse_args as parse_training_args,
)
from scripts.prefilling_v2.eval_longbench_mfen import (  # noqa: E402
    configure_eval_trainables,
    load_trainables,
)


def decoder_stack(model):
    seen = set()
    cur = model
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if all(hasattr(cur, name) for name in ("layers", "embed_tokens", "norm", "rotary_emb")):
            return cur
        nxt = getattr(cur, "model", None)
        if nxt is None or nxt is cur:
            nxt = getattr(cur, "base_model", None)
        cur = nxt
    raise RuntimeError(f"no decoder stack on {type(model)}")


def _mix(anchor, refined, beta):
    if beta <= 0.0:
        return refined
    if beta >= 1.0:
        return anchor
    return (beta * anchor.float() + (1.0 - beta) * refined.float()).to(dtype=anchor.dtype)


def _integrate(x0, evaluate, k, strategy, beta):
    if strategy == "naive":
        x = x0
        for _ in range(k):
            x = evaluate(x)
        return x
    x = x0
    anchor = None
    step = 1.0 / k
    for i in range(k):
        y = evaluate(x)
        if i == 0:
            anchor = y
        x = (x.float() + step * (y.float() - x.float())).to(dtype=x0.dtype)
    return _mix(anchor, x, beta)


def apply_loop(stack, start, end, k, beta, strategy, mode):
    def run_span(hidden, a, b, attention_mask, position_ids, cache_position, position_embeddings):
        for idx in range(a, b + 1):
            out = stack.layers[idx](
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden

    def forward(
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        **kwargs,
    ):
        del past_key_values, use_cache, kwargs
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = stack.embed_tokens(input_ids)
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        hidden = inputs_embeds
        position_embeddings = stack.rotary_emb(hidden, position_ids)
        n_layers = len(stack.layers)
        if start > 0:
            hidden = run_span(hidden, 0, start - 1, attention_mask, position_ids, cache_position, position_embeddings)
        if mode == "block":
            def evaluate(x):
                return run_span(x, start, end, attention_mask, position_ids, cache_position, position_embeddings)
            hidden = _integrate(hidden, evaluate, k, strategy, beta)
        else:
            for idx in range(start, end + 1):
                def evaluate(x, i=idx):
                    return run_span(x, i, i, attention_mask, position_ids, cache_position, position_embeddings)
                hidden = _integrate(hidden, evaluate, k, strategy, beta)
        if end + 1 < n_layers:
            hidden = run_span(hidden, end + 1, n_layers - 1, attention_mask, position_ids, cache_position, position_embeddings)
        hidden = stack.norm(hidden)
        from transformers.modeling_outputs import BaseModelOutput
        return BaseModelOutput(last_hidden_state=hidden)

    if not hasattr(stack, "_tfl_orig_forward"):
        stack._tfl_orig_forward = stack.forward
    stack.forward = forward
    return stack


def clear_loop(stack):
    orig = getattr(stack, "_tfl_orig_forward", None)
    if orig is not None:
        stack.forward = orig


def load_model(device):
    args = parse_training_args(
        [
            "--config",
            "/Data/prefilling-dllm/train/configs/v2-noruler-1b.json",
            "--no_gradient_checkpointing",
        ]
    )
    _set_seed(0)
    model, tokenizer, plan = _build_model_and_tokenizer(args, device)
    configure_eval_trainables(model, args)
    n_loaded = load_trainables(
        model,
        Path("/Data/prefilling-dllm/train/outputs/v2-noruler-1b/step-5000"),
    )
    model.eval()
    stack = decoder_stack(model)
    print(
        json.dumps(
            {
                "loaded": n_loaded,
                "layers": len(stack.layers),
                "route_layers": list(plan.route_layers),
            }
        ),
        flush=True,
    )
    return model, tokenizer, stack


def example_text(doc, include_answer):
    text = f"Question: {doc['question']}\nAnswer:"
    if include_answer:
        labels = list(doc["choices"]["label"])
        answer = doc["choices"]["text"][labels.index(doc["answerKey"])]
        text += " " + answer
    return text


def gold_index(doc):
    return list(doc["choices"]["label"]).index(doc["answerKey"])


def encode_pair(tokenizer, context, continuation):
    n_spaces = len(context) - len(context.rstrip(" "))
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    ctx = tokenizer.encode(context, add_special_tokens=False)
    whole = tokenizer.encode(context + continuation, add_special_tokens=False)
    if whole[: len(ctx)] != ctx:
        ctx = ctx[:-1]
        if whole[: len(ctx)] != ctx:
            raise RuntimeError("context is not a prefix of context+continuation")
    if len(whole) <= len(ctx):
        raise RuntimeError("continuation produced no tokens")
    return whole, len(ctx)


@torch.inference_mode()
def score_one(model, tokenizer, ids, answer_start, mask_id, chunk_size=64):
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    width = ((len(ids) + chunk_size - 1) // chunk_size) * chunk_size
    tokens = torch.full((1, width), int(pad_id), dtype=torch.long, device=device)
    tokens[0, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    masked = tokens.clone()
    masked[0, answer_start:len(ids)] = mask_id
    attn = torch.zeros_like(tokens)
    attn[0, : len(ids)] = 1
    out = model(input_ids=masked, attention_mask=attn)
    logits = out.logits
    logp = F.log_softmax(logits.float(), dim=-1)
    total = torch.zeros((), device=device)
    n = 0
    for pos in range(answer_start, len(ids)):
        total = total + logp[0, pos, ids[pos]]
        n += 1
    return float(total), n


def evaluate(model, tokenizer, docs, prefix, mask_id):
    correct = correct_norm = 0
    for doc in docs:
        context = prefix + ("\n\n" if prefix else "") + example_text(doc, False)
        raw = []
        norm = []
        for choice in doc["choices"]["text"]:
            ids, start = encode_pair(tokenizer, context, " " + choice)
            total, n = score_one(model, tokenizer, ids, start, mask_id)
            raw.append(total)
            norm.append(total / max(n, 1))
        gold = gold_index(doc)
        correct += int(max(range(len(raw)), key=raw.__getitem__) == gold)
        correct_norm += int(max(range(len(norm)), key=norm.__getitem__) == gold)
    n = len(docs)
    return {
        "n": n,
        "acc": correct / n,
        "acc_norm": correct_norm / n,
        "correct": correct,
        "correct_norm": correct_norm,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--nshards", type=int, required=True)
    parser.add_argument("--start", type=int, default=12)
    parser.add_argument("--end", type=int, default=15)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--shots", type=int, default=25)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sanity", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    model, tokenizer, stack = load_model(device)
    mask_id = int(tokenizer.mask_token_id)
    if args.sanity:
        ids = tokenizer.encode(
            "Question: Which gas do plants absorb?\nAnswer: carbon dioxide",
            add_special_tokens=False,
        )
        start = max(len(ids) - 2, 1)
        base, _ = score_one(model, tokenizer, ids, start, mask_id)
        apply_loop(stack, args.start, args.end, k=1, beta=0.0, strategy="euler", mode="block")
        ident, _ = score_one(model, tokenizer, ids, start, mask_id)
        print(f"sanity base={base:.4f} k1={ident:.4f} abs={abs(base - ident):.6f}", flush=True)
        if abs(base - ident) > 1e-3:
            raise SystemExit("K=1 loop does not match the checkpoint")
        print("sanity ok", flush=True)
        return

    blob = json.loads(Path(args.data).read_text())
    train, test = blob["train"], blob["test"]
    docs = [test[i] for i in range(args.shard, len(test), args.nshards)]
    chunks = [example_text(doc, True) for doc in train[: args.shots]]
    prefix = "\n\n".join(chunks)
    print(f"shard {args.shard}/{args.nshards} docs={len(docs)}", flush=True)

    methods = [
        ("baseline", None),
        ("rk", ("euler", args.beta, "block")),
        ("euler", ("euler", 0.0, "block")),
        ("naive", ("naive", 0.0, "block")),
    ]
    results = {
        "shard": args.shard,
        "window": [args.start, args.end],
        "k": args.k,
        "beta": args.beta,
        "model": "v2-noruler-1b/step-5000",
        "methods": {},
    }
    for name, cfg in methods:
        if cfg is None:
            clear_loop(stack)
        else:
            strategy, beta, mode = cfg
            apply_loop(stack, args.start, args.end, k=args.k, beta=beta, strategy=strategy, mode=mode)
        stats = evaluate(model, tokenizer, docs, prefix, mask_id)
        results["methods"][name] = stats
        print(f"{name} n={stats['n']} acc={stats['acc']:.4f} acc_norm={stats['acc_norm']:.4f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
