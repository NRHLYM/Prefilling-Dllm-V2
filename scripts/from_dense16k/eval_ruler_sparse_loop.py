#!/usr/bin/env python3
"""RULER eval with a training-free loop on selected sparse (route) layers.

The loop is the damped Euler step from Chen et al., arXiv:2605.23872:
each selected layer g is re-applied as K substeps of size 1/K, then mixed
with the first application. Sparse layers are the route layers (one every
four layers: index % 4 == 3). ``all`` loops each of them, ``first`` only the
earliest, ``last`` only the latest. Cached decode would skip the loop, so
generation uses a full forward every step.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch


def _decoder_stack(model):
    seen = set()
    current = model
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if all(hasattr(current, name) for name in ("layers", "norm", "embed_tokens")):
            return current
        nxt = getattr(current, "model", None)
        if nxt is None or nxt is current:
            nxt = getattr(current, "base_model", None)
        current = nxt
    raise RuntimeError("could not find the Dream decoder stack")


def _mix(anchor, refined, beta):
    if beta <= 0.0:
        return refined
    if beta >= 1.0:
        return anchor
    return (beta * anchor.float() + (1.0 - beta) * refined.float()).to(dtype=anchor.dtype)


def _integrate(x0, evaluate, k, beta):
    x = x0
    anchor = None
    step = 1.0 / k
    for i in range(k):
        y = evaluate(x)
        if i == 0:
            anchor = y
        x = (x.float() + step * (y.float() - x.float())).to(dtype=x0.dtype)
    return _mix(anchor, x, beta)


def _wrap_layer(layer, k, beta):
    if getattr(layer, "_tfl_looped", False):
        return
    orig = layer.forward

    def forward(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        _orig=orig,
        _k=k,
        _beta=beta,
        **kwargs,
    ):
        del past_key_value, output_attentions, use_cache, kwargs
        attn = layer.self_attn
        first_cache = None
        seen = False

        def evaluate(x, _attn=attention_mask, _pos=position_ids, _cache_pos=cache_position, _emb=position_embeddings):
            nonlocal first_cache, seen
            out = _orig(
                x,
                attention_mask=_attn,
                position_ids=_pos,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=_cache_pos,
                position_embeddings=_emb,
            )
            # Keep the KV from the first application. Later substeps would
            # overwrite the prefill capture with a state later layers never
            # trained to read.
            if not seen:
                first_cache = getattr(attn, "_captured_prefill_cache", None)
                seen = True
            return out[0]

        hidden = _integrate(hidden_states, evaluate, _k, _beta)
        if seen and first_cache is not None:
            attn._captured_prefill_cache = first_cache
        return (hidden,)

    layer.forward = forward
    layer._tfl_looped = True


def _snap_cache(cache):
    def clone(value):
        return None if value is None else value.detach().clone()

    return (
        clone(cache.key),
        clone(cache.value),
        clone(cache.key_valid),
        clone(cache.landmark_keys),
        clone(cache.prior_bias),
    )


def _restore_cache(cache, snap):
    cache.key.copy_(snap[0])
    cache.value.copy_(snap[1])
    cache.key_valid.copy_(snap[2])
    if snap[3] is not None:
        cache.landmark_keys.copy_(snap[3])
    if snap[4] is not None:
        cache.prior_bias.copy_(snap[4])


def install(which: str, k: int, beta: float) -> None:
    import prefilling_v2.fastdllm_v1 as fastdllm
    import prefilling_v2.train_fulltext as train_fulltext

    original_build = train_fulltext._build_model_and_tokenizer

    def build(args, device):
        model, tokenizer, plan = original_build(args, device)
        route = [int(i) for i in plan.route_layers]
        if which == "all":
            chosen = route
        elif which == "first":
            chosen = route[:1]
        elif which == "last":
            chosen = route[-1:]
        else:
            raise SystemExit(f"unknown loop selection {which}")
        if not chosen:
            raise SystemExit("model has no route layers to loop")
        stack = _decoder_stack(model)
        for index in chosen:
            _wrap_layer(stack.layers[index], k, beta)
        model._tfl_loop_layers = tuple(chosen)
        model._tfl_loop_k = int(k)
        model._tfl_loop_beta = float(beta)
        print(
            json.dumps(
                {
                    "loop": which,
                    "loop_layers": chosen,
                    "route_layers": route,
                    "k": k,
                    "beta": beta,
                    "cache": "first",
                }
            ),
            flush=True,
        )
        return model, tokenizer, plan

    train_fulltext._build_model_and_tokenizer = build

    if getattr(fastdllm.DreamRouteFastDLLM, "_tfl_cached_patched", False):
        return
    original_cached = fastdllm.DreamRouteFastDLLM.cached_forward

    def cached_forward(self, input_ids, block, cache, landmark_positions=None):
        chosen = set(getattr(self.model, "_tfl_loop_layers", ()) or ())
        k = int(getattr(self.model, "_tfl_loop_k", 1) or 1)
        beta = float(getattr(self.model, "_tfl_loop_beta", 0.0))
        if not chosen or k <= 1:
            return original_cached(self, input_ids, block, cache, landmark_positions)

        core = self._core()
        if input_ids.shape != cache.position_ids.shape:
            raise ValueError("input_ids must match the cached physical sequence")
        if len(core.model.layers) != len(cache.layers):
            raise ValueError("cache layer count does not match the Dream model")

        home = input_ids.device
        query_home = block.query_positions.to(device=home, dtype=torch.long)
        hidden_states = fastdllm._embed_partial_inputs(
            self.model, core, input_ids, query_home, landmark_positions,
        )
        pos_home = query_home.to(device=cache.position_ids.device)
        partial_position_ids = cache.position_ids.index_select(1, pos_home)
        position_embeddings = core.model.rotary_emb(
            hidden_states,
            partial_position_ids.to(device=hidden_states.device),
        )

        def _on(value, device):
            if torch.is_tensor(value):
                return value.to(device=device, non_blocking=True)
            if isinstance(value, (tuple, list)):
                return type(value)(_on(item, device) for item in value)
            return value

        routing_calls = 0
        for layer_idx, layer in enumerate(core.model.layers):
            def step(hidden, layer=layer, layer_idx=layer_idx):
                layer_dev = next(layer.parameters()).device
                hidden = hidden.to(layer_dev, non_blocking=True)
                residual = hidden
                normalized = layer.input_layernorm(hidden)
                qpos = query_home.to(layer_dev)
                upd = block.kv_update_positions.to(device=layer_dev, dtype=torch.long)
                chunks = block.affected_chunks.to(device=layer_dev, dtype=torch.long)
                layer_chunks = (
                    chunks
                    if isinstance(layer.self_attn, fastdllm.KernelDreamFullRouteAttention)
                    else chunks.new_empty(0)
                )
                attention_output, layer_stats = fastdllm.cached_attention_forward(
                    layer.self_attn,
                    normalized,
                    position_ids=_on(partial_position_ids, layer_dev),
                    position_embeddings=_on(position_embeddings, layer_dev),
                    query_positions=qpos,
                    kv_update_positions=upd,
                    affected_chunks=layer_chunks,
                    cache=cache.layers[layer_idx],
                )
                hidden = residual + attention_output.to(layer_dev)
                residual = hidden
                hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
                return hidden, int(layer_stats.routing_calls)

            if layer_idx in chosen:
                saved = {"snap": None}

                def evaluate(hidden, step=step, saved=saved, layer_cache=cache.layers[layer_idx]):
                    updated, _calls = step(hidden)
                    if saved["snap"] is None:
                        saved["snap"] = _snap_cache(layer_cache)
                    return updated

                hidden_states = _integrate(
                    hidden_states.to(next(layer.parameters()).device),
                    evaluate,
                    k,
                    beta,
                )
                _restore_cache(cache.layers[layer_idx], saved["snap"])
                routing_calls += k
            else:
                hidden_states, calls = step(hidden_states)
                routing_calls += calls

        norm_dev = next(core.model.norm.parameters()).device
        hidden_states = core.model.norm(hidden_states.to(norm_dev, non_blocking=True))
        head_dev = next(core.lm_head.parameters()).device
        logits = core.lm_head(hidden_states.to(head_dev, non_blocking=True))
        return fastdllm.CachedForwardOutput(
            logits=logits.to(home, non_blocking=True),
            query_positions=query_home,
            routing_calls=routing_calls,
        )

    fastdllm.DreamRouteFastDLLM.cached_forward = cached_forward
    fastdllm.DreamRouteFastDLLM._tfl_cached_patched = True


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--loop", choices=["all", "first", "last"], required=True)
    parser.add_argument("--loop-k", type=int, default=3)
    parser.add_argument("--loop-beta", type=float, default=0.5)
    args, rest = parser.parse_known_args()
    if args.loop_k < 1:
        raise SystemExit("--loop-k must be >= 1")
    install(args.loop, args.loop_k, args.loop_beta)
    sys.argv = [sys.argv[0], *rest]
    import eval_ruler

    eval_ruler.main()


if __name__ == "__main__":
    main()
