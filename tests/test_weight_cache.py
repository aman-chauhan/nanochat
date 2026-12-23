"""
nanochat/weight_cache.py must change speed only: training with the cache on is bit-identical
to training with it off, for bf16 casts and for FP8, eager and compiled. Example run:

python -m pytest tests/test_weight_cache.py -v

The checks run in a subprocess with NANOCHAT_DTYPE=bfloat16. The compute dtype is fixed at
import, and the CPU default (fp32) makes every Linear cast a no-op, leaving nothing to cache.
Every training run takes 2 micro-steps per optimizer step, since reuse across micro-steps is
the whole point of the cache.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import pytest

HAS_CPU_INDUCTOR = importlib.util.find_spec("setuptools") is not None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def worker(*args):
    env = dict(os.environ, NANOCHAT_DTYPE="bfloat16")
    if "--compiled" not in args: # eager checks: the optimizer's compiled step runs eagerly too (same math), as on
        env["TORCHDYNAMO_DISABLE"] = "1" # CPU it would need setuptools, which the training environment lacks
    r = subprocess.run([sys.executable, "-m", "tests.test_weight_cache", *args], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def train_args(cache, fp8, compiled, grouped):
    return [f"--cache={cache}"] + (["--fp8"] if fp8 else []) + (["--compiled"] if compiled else []) + (["--grouped"] if grouped else [])


def assert_same_training(a, b):
    assert a["losses"] == b["losses"]
    assert a["eval_loss"] == b["eval_loss"]
    assert a["state_hash"] == b["state_hash"]


# -----------------------------------------------------------------------------
# Tests

@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("grouped", [False, True], ids=["loop", "grouped"])
def test_training_bit_identical_eager(fp8, grouped):
    off = worker("train", *train_args("off", fp8, False, grouped))
    on = worker("train", *train_args("eager", fp8, False, grouped))
    assert on["cached"] > 0 and on["stale_at_end"] == []
    assert on["state_keys"] == off["state_keys"] # buffers are non-persistent: checkpoints unchanged
    assert_same_training(off, on)


@pytest.mark.skipif(not HAS_CPU_INDUCTOR, reason="CPU torch.compile needs setuptools")
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_training_bit_identical_compiled(fp8):
    # grouped: the expert path the GPU takes. Both ways of refreshing: eager ops and a compiled function.
    # FP8 uses the aot_eager backend: the whole-model FP8 graph crashes CPU inductor ("stack smashing
    # detected") with the cache off too, a CPU code-generation bug. aot_eager still runs dynamo and
    # AOT autograd, which is where buffers and custom Functions could go wrong; GPU inductor rounding
    # is checked by scripts/moe_speed_bench.py --part=weight-cache.
    backend = ["--backend=aot_eager"] if fp8 else []
    off = worker("train", *train_args("off", fp8, True, True), *backend)
    for refresh in ("eager", "compiled"):
        on = worker("train", *train_args(refresh, fp8, True, True), *backend)
        assert on["cached"] > 0 and on["stale_at_end"] == []
        assert_same_training(off, on)


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_what_gets_cached(fp8):
    # every bf16-cast Linear weight, both expert stacks, and 3 tensors per Float8Linear; nothing else
    r = worker("inventory", *(["--fp8"] if fp8 else []))
    assert r["actual"] == r["expected"]
    assert r["counts"]["cast"] > 0 and r["counts"]["experts"] > 0
    assert (r["counts"]["fp8"] > 0) == fp8


def test_cache_is_used_and_staleness_is_caught():
    r = worker("stale")
    assert r["fresh_after_enable"] == []
    assert r["output_changes_when_cache_is_corrupted"] # forward really reads the cache
    assert r["stale_after_inplace_edit"] == ["transformer.h.0.attn.c_q.weight_cached"]
    assert r["fresh_after_refresh"] == []
    assert r["fresh_after_hooked_step"] == []
    assert len(r["stale_after_unhooked_step"]) == r["cached"] # every weight moved, nothing refreshed
    assert r["double_enable_refused"]


# -----------------------------------------------------------------------------
# Worker, run in a subprocess with NANOCHAT_DTYPE=bfloat16

def build(fp8, n_layer=3, moe_last_n=2, num_experts=8):
    """Tiny model: layer 0 dense, the rest MoE. Optionally FP8, with base_train's filter."""
    import torch
    import torch.nn as nn
    from nanochat.common import compute_init
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(sequence_len=32, vocab_size=64, n_layer=n_layer, n_head=2, n_kv_head=2, n_embd=128,
                       num_experts=num_experts, top_k=1, moe_last_n=moe_last_n)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    compute_init("cpu", seed=0)
    model.init_weights()
    if fp8:
        from nanochat.fp8 import convert_to_float8_training
        def keep(mod, fqn): # base_train's fp8_module_filter
            return (isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0
                    and min(mod.in_features, mod.out_features) >= 128)
        convert_to_float8_training(model, module_filter_fn=keep)
    return model


def grouped_forward(self, x, num_tokens_per_expert):
    """ExpertGroup.forward's CUDA branch, verbatim, so CPU runs take the grouped_mm path."""
    import torch
    from nanochat.moe import run_experts_grouped_mm
    from nanochat.weight_cache import cast
    w_up, w_down = cast(self, "w_up", torch.bfloat16), cast(self, "w_down", torch.bfloat16)
    return run_experts_grouped_mm(w_up, w_down, x, num_tokens_per_expert)


def run_train(args):
    import torch
    from nanochat import weight_cache
    from nanochat.moe import ExpertGroup
    if args.grouped:
        ExpertGroup.forward = grouped_forward
    torch._dynamo.config.capture_scalar_outputs = True # as base_train
    model = build(args.fp8)
    cached = 0
    if args.cache != "off":
        cached, _ = weight_cache.enable(model, compile_refresh=args.cache == "compiled")
    optimizer = model.setup_optimizer()
    for group in optimizer.param_groups:
        group["lr"] *= 0.05
    if args.cache != "off":
        weight_cache.refresh_after_each_step(optimizer, model)
    step_fn = torch.compile(model, dynamic=False, backend=args.backend) if args.compiled else model
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(4):
        for _ in range(2): # micro-steps
            x = torch.randint(0, 64, (4, 32), generator=g)
            loss = step_fn(x, x.roll(-1, 1))
            (loss / 2).backward()
            losses.append(loss.item())
        model.update_moe_balancing()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    with torch.no_grad(): # evaluation after the last step must see the updated weights
        x = torch.randint(0, 64, (4, 32), generator=g)
        eval_loss = model(x, x.roll(-1, 1)).item()
    h = hashlib.sha256()
    state = model.state_dict()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].detach().float().numpy().tobytes())
    print(json.dumps(dict(losses=losses, eval_loss=eval_loss, state_hash=h.hexdigest(), state_keys=sorted(state),
                          cached=cached, stale_at_end=weight_cache.check_fresh(model) if cached else [])))


def run_inventory(fp8):
    from nanochat import gpt, moe, weight_cache
    from nanochat.fp8 import Float8Linear
    model = build(fp8)
    weight_cache.enable(model)
    expected, counts = [], dict(cast=0, experts=0, fp8=0)
    for name, m in model.named_modules():
        if isinstance(m, Float8Linear):
            expected += [f"{name}.weight_fp8{s}_cached" for s in ("", "_inv", "_t")]; counts["fp8"] += 1
        elif isinstance(m, (gpt.Linear, moe.Linear)):
            expected.append(f"{name}.weight_cached"); counts["cast"] += 1
        elif isinstance(m, moe.ExpertGroup):
            expected += [f"{name}.w_up_cached", f"{name}.w_down_cached"]; counts["experts"] += 1
    actual = sorted(n for n, _ in model.named_buffers() if n.endswith(weight_cache.SUFFIX))
    print(json.dumps(dict(expected=sorted(expected), actual=actual, counts=counts)))


def run_stale():
    import torch
    from nanochat import weight_cache
    model = build(fp8=False)
    cached, _ = weight_cache.enable(model)
    out = dict(cached=cached, fresh_after_enable=weight_cache.check_fresh(model))
    x = torch.randint(0, 64, (2, 32))
    with torch.no_grad():
        # lm_head: attention and MLP output projections start at zero, so their inputs don't matter yet
        before = model(x)
        buf = model.lm_head.weight_cached
        saved = buf.clone()
        buf.mul_(-1)
        out["output_changes_when_cache_is_corrupted"] = not torch.equal(before, model(x))
        buf.copy_(saved)
        model.transformer.h[0].attn.c_q.weight.mul_(2.0)
    out["stale_after_inplace_edit"] = weight_cache.check_fresh(model)
    weight_cache.refresh(model)
    out["fresh_after_refresh"] = weight_cache.check_fresh(model)
    optimizer = model.setup_optimizer()
    handle = weight_cache.refresh_after_each_step(optimizer, model)
    def step():
        model(x, x.roll(-1, 1)).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    step()
    out["fresh_after_hooked_step"] = weight_cache.check_fresh(model)
    handle.remove()
    step()
    out["stale_after_unhooked_step"] = weight_cache.check_fresh(model)
    try:
        weight_cache.enable(model)
        out["double_enable_refused"] = False
    except RuntimeError:
        out["double_enable_refused"] = True
    print(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "inventory", "stale"])
    p.add_argument("--cache", choices=["off", "eager", "compiled"], default="off")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--compiled", action="store_true")
    p.add_argument("--grouped", action="store_true")
    p.add_argument("--backend", default="inductor")
    a = p.parse_args()
    {"train": lambda: run_train(a), "inventory": lambda: run_inventory(a.fp8), "stale": run_stale}[a.mode]()
