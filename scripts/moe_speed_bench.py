"""
Speed checks for this branch. Measurement only. Two parts:

    python -m scripts.moe_speed_bench                        # dispatch rewrite, one H100, ~15 minutes
    python -m scripts.moe_speed_bench --part=weight-cache    # once-per-step weight cache, ~45 minutes
    python -m scripts.moe_speed_bench --part=rounding        # are their differences normal rounding? ~10 minutes
    python -m scripts.moe_speed_bench --smoke [--part=...]   # tiny shapes on CPU, tests the plumbing only

Part "dispatch" (the default):

Three versions of MoE.forward are compared:
  reference  the pinned code (e451268): indexing for dispatch, scatter-into-zeros for combine
  exact      this branch: Permute for dispatch (gather backward), same combine. Bit-identical
             eager; compiled, it rounds the router and input gradients slightly differently,
             within normal rounding (--part=rounding, H100, 2026-12-20)
  fused      Permute for both, no zeros buffer or size-1 sum. Fewer roundings when compiled,
             so NOT bit-identical; measured to show what exactness costs

Steps:
  1. verify   one depth-16-shaped MoE layer, bf16, eager and compiled: is exact bit-identical
              to reference? fused is reported as a max difference. Then 3 compiled training
              steps of the depth-16 MoE model. Bit-identity is the strict check; --part=rounding
              applies the study's rule (normal rounding).
  2. layer    compiled forward + backward of one MoE layer, CUDA-event timing
  3. step     full base_train-style training steps for dense, reference, exact and fused,
              one process each, median ms per step after 11 warm-up steps
  4. profile  2 profiled steps per MoE version: kernel ms per step by component, using
              scripts/step0_profile.py's classification plus a "conversions and copies" bucket

Part "weight-cache" (nanochat/weight_cache.py), dense and MoE (exact), each in bf16 and FP8:
  1. verify   single layers, compiled, cache off vs on: a bf16 MoE layer, a MoE layer with its
              shared expert in FP8, and one Float8Linear, all compiled with a compiled refresh.
              Then 3 compiled training steps per model and precision, cache off vs refresh modes,
              with a dense bf16 control run twice. Eager refresh is skipped for FP8: under a
              compiled model it is not bit-identical (see nanochat/weight_cache.py).
  2. step     median ms per step for every model x precision x {off, eager, compiled}; MoE
              runs are also profiled. FP8 converts Linear layers as base_train --fp8 does, so
              routed experts stay bf16 (nanochat has no FP8 grouped matmul).

Part "rounding": the two parts above check bit-identity, which is stricter than the study's rule
(Section 9: reject any change that alters outputs beyond normal rounding). Training already runs
compiled code, which rounds differently from eager code; that difference is the rounding the study
has accepted all along. So for one layer, forward + backward, per tensor:
  envelope  current code compiled vs current code eager
  control   current code compiled twice (is compiled code deterministic?)
  change    new code compiled vs current code compiled
A change PASSES if, for every tensor, both hold:
  relative difference (norm of diff / norm)  <= max(ROUNDING_FACTOR x envelope's, 2^-8, one bf16 unit roundoff)
  largest element difference                 <= max(ROUNDING_FACTOR x envelope's, 2^-6 of the tensor's magnitude)
The second catches a real bug confined to a few rows, which a norm would dilute. The floors matter where
compiled and eager code happen to round identically (the envelope is then 0, as on CPU). Fixed before any
GPU result.
Layers: the dispatch rewrite (exact, fused) on a bf16 MoE layer; the weight cache (eager and compiled
refresh) on a bf16 MoE layer, a MoE layer with an FP8 shared expert, and one Float8Linear. Plus a
direct test of the FP8 suspicion: does torch.compile compute the same FP8 scale and bytes as eager?

Writes run_records/moe_speed/*.json and prints a summary.
"""
import os
import pickle
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True") # same as base_train
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True") # the name torch 2.9.1 honours, as base_train
import argparse
import gzip
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time

import torch

import torch.nn.functional as F

from nanochat.moe import ExpertGroup, MoE, Permute, TopKRouter, run_experts_for_loop
from nanochat.weight_cache import cast

VARIANTS = ("reference", "exact", "fused")                  # the dispatch part
CANDIDATES = ("top1max", "router_shared", "stack") # plan A7, each on top of exact. expert_loop was dropped after session B
                                             # attempt 1: outside torch.compile it ran out of memory at d16, batch 32.
                                             # stack (session C): fused + top1max + router_shared together
ALL_VARIANTS = VARIANTS + CANDIDATES
PROFILED_STEPS = 2
# Per depth: device batch, warm-up and timed steps. Depth 24 MoE at device batch 16 would need about
# 78 GB of the H100's 80 by the depth-16 run's memory per token, hence 8.
DEPTH_DEFAULTS = {16: dict(device_batch_size=32, warmup=11, timed=30),
                  24: dict(device_batch_size=8, warmup=6, timed=12),
                  2: dict(device_batch_size=1, warmup=1, timed=2)} # depth 2: CPU plumbing tests only
SEQ_LEN = {2: 256} # CPU tests; every GPU depth trains at 2048
ACCUM = 8 # default micro-steps per optimizer step, as in the depth-16 study runs (524,288 tokens at depth 16)
# Set from the command line (--device-batch-size, --tokens-per-step). Unlike session B's override, a non-default
# value shows in the file names, so results at different batches never overwrite each other.
OVERRIDES = {"device_batch_size": None, "tokens_per_step": None, "kv_heads": None}
FP8_SCOPES = ("none", "all", "attention", "shared", "mlp", "lm_head")


def model_shape(depth):
    """base_train's sizing: width depth * 64 rounded up to the 128 head size, one head per 128."""
    n_embd = -(-depth * 64 // 128) * 128
    return dict(n_layer=depth, n_embd=n_embd, n_head=n_embd // 128)


def config(variant="exact", depth=16, fp8="none", fp8_experts=False, cache="off", rep=0, device_batch_size=None,
           deterministic=False, tokens_per_step=None, kv_heads=None, count_sort=False, fused_grad=False, compile_mode="default",
           muon_stacked=False, mem_budget=None, recompute_act=False):
    """One training configuration for a worker. fp8: "none", "all" (base_train --fp8), or a comma list of
    FP8_SCOPES to convert only those Linear layers. rep numbers repeat processes. tokens_per_step sets the
    micro-steps (accum); by default it is ACCUM micro-steps of the device batch."""
    d = DEPTH_DEFAULTS[depth]
    assert fp8 in ("none", "all") or all(x in FP8_SCOPES[2:] for x in fp8.split(",")), fp8
    dbs = device_batch_size or OVERRIDES["device_batch_size"] or d["device_batch_size"]
    micro = dbs * SEQ_LEN.get(depth, 2048)
    tokens = tokens_per_step or OVERRIDES["tokens_per_step"] or ACCUM * micro
    assert tokens % micro == 0, f"tokens per step {tokens} is not a multiple of the micro-batch {micro}"
    n_head = model_shape(depth)["n_head"]
    kv = kv_heads or OVERRIDES["kv_heads"] or n_head # GQA: key/value heads; default = n_head, as base_train
    assert n_head % kv == 0, f"{kv} key/value heads don't divide {n_head} heads"
    return dict(variant=variant, depth=depth, fp8=fp8, fp8_experts=fp8_experts, cache=cache, rep=rep,
                device_batch_size=dbs, warmup=d["warmup"], timed=d["timed"], deterministic=deterministic,
                accum=tokens // micro, kv_heads=kv, count_sort=count_sort, fused_grad=fused_grad, compile_mode=compile_mode,
                muon_stacked=muon_stacked, **({} if mem_budget is None else dict(mem_budget=mem_budget)),
                **(dict(recompute_act=True) if recompute_act else {}))


def config_tag(c):
    """File-name tag. Defaults add nothing, so earlier result files keep their names (step_exact_fp8.json)."""
    parts = [c["variant"]]
    if c["depth"] != 16:
        parts.append(f"d{c['depth']}")
    if c["device_batch_size"] != DEPTH_DEFAULTS[c["depth"]]["device_batch_size"]:
        parts.append(f"dbs{c['device_batch_size']}")
    if c.get("kv_heads", model_shape(c["depth"])["n_head"]) != model_shape(c["depth"])["n_head"]:
        parts.append(f"kv{c['kv_heads']}")
    if c.get("accum", ACCUM) != ACCUM:
        parts.append(f"tok{c['accum'] * c['device_batch_size'] * SEQ_LEN.get(c['depth'], 2048) // 1024}k")
    if c["fp8"] == "all":
        parts.append("fp8")
    elif c["fp8"] != "none":
        parts.append("fp8-" + c["fp8"].replace(",", "+"))
    if c["fp8_experts"]:
        parts.append("fp8x")
    if c["cache"] != "off":
        parts.append(f"cache-{c['cache']}")
    if c.get("count_sort"):
        parts.append("count")
    if c.get("fused_grad"):
        parts.append("fgrad")
    if c.get("muon_stacked"):
        parts.append("mstack")
    if c.get("compile_mode", "default") != "default":
        parts.append("cg")
    if c.get("mem_budget") is not None:
        parts.append(f"mb{c['mem_budget']:g}")
    if c.get("recompute_act"):
        parts.append("ract")
    if c.get("deterministic"):
        parts.append("det")
    if c["rep"]:
        parts.append(f"rep{c['rep']}")
    return "_".join(parts)


def reference_forward(self, x):
    """MoE.forward as of e451268, verbatim apart from comments."""
    B, S, D = x.shape
    x_flat = x.view(-1, D)
    top_scores, selected_experts, num_tokens_per_expert = self.router(x_flat)
    token_indices_sorted = torch.argsort(selected_experts.view(-1), stable=True)
    scores_sorted = top_scores.view(-1)[token_indices_sorted]
    token_ids = token_indices_sorted // self.top_k
    routed_input = x_flat[token_ids]
    shared_output = self.shared_expert(x_flat)
    routed_output = self.experts(routed_input, num_tokens_per_expert)
    routed_output = routed_output * scores_sorted.unsqueeze(-1).to(routed_output.dtype)
    combined = torch.zeros(B * S * self.top_k, D, dtype=routed_output.dtype, device=routed_output.device)
    combined[token_indices_sorted] = routed_output
    output = combined.view(B * S, self.top_k, D).sum(dim=1)
    output = output + shared_output
    return output.view(B, S, D)


def fused_forward(self, x):
    """Permute for dispatch and combine. Not bit-identical when compiled (see module docstring)."""
    B, S, D = x.shape
    x_flat = x.view(-1, D)
    top_scores, selected_experts, num_tokens_per_expert = self.router(x_flat)
    order = torch.argsort(selected_experts.view(-1), stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    scores_sorted = Permute.apply(top_scores.view(-1), order, inverse)
    x_slots = x_flat if self.top_k == 1 else x_flat.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, D)
    routed_input = Permute.apply(x_slots, order, inverse)
    shared_output = self.shared_expert(x_flat)
    routed_output = self.experts(routed_input, num_tokens_per_expert)
    routed_output = routed_output * scores_sorted.unsqueeze(-1).to(routed_output.dtype)
    combined = Permute.apply(routed_output, inverse, order)
    output = combined if self.top_k == 1 else combined.view(B * S, self.top_k, D).sum(dim=1)
    output = output + shared_output
    return output.view(B, S, D)


# -----------------------------------------------------------------------------
# Candidates (plan A7). Each is the exact dispatch plus one change. Fixed routing (plan A5) is honored by
# every router path, so the accuracy check can give all versions the same routes.

FORCED = {"selected": None} # (T, K) expert indices to use instead of the router's choice, or None


def _select(self, biased_scores, argmax):
    if FORCED["selected"] is not None:
        return FORCED["selected"]
    if argmax and self.top_k == 1:
        return biased_scores.argmax(dim=-1, keepdim=True)
    return torch.topk(biased_scores, k=self.top_k, dim=-1, sorted=False)[1]


def route_from_logits(self, logits, argmax=False):
    """TopKRouter.forward after the gate matmul, verbatim except for the selection (see _select)."""
    scores = torch.sigmoid(logits.float())
    biased_scores = scores + self.expert_bias
    selected_experts = _select(self, biased_scores, argmax)
    top_scores = scores.gather(dim=-1, index=selected_experts)
    num_tokens_per_expert = torch.histc(selected_experts.float().view(-1), bins=self.num_experts, min=0, max=self.num_experts)
    if self.training:
        self.tokens_per_expert_counter += num_tokens_per_expert
    return top_scores, selected_experts, num_tokens_per_expert


ROUTER_PINNED = TopKRouter.forward
EXPERTS_PINNED = ExpertGroup.forward


def router_forced(self, x):
    """The pinned router with the selection taken from FORCED when set (plan A5)."""
    return route_from_logits(self, self.gate(x))


def router_top1max(self, x):
    """Top-1 by argmax instead of topk. argmax documents first-index ties; topk's tie order is unspecified."""
    return route_from_logits(self, self.gate(x), argmax=True)


def router_shared_forward(self, x):
    """exact, with the router's E outputs computed in the shared expert's first matmul: both read x_flat,
    so one GEMM of width hidden + E replaces two, and the input gradient is one GEMM too. BF16 only."""
    from nanochat.fp8 import Float8Linear
    se, r = self.shared_expert, self.router
    assert not isinstance(se.w_up, Float8Linear), "router_shared is BF16 only"
    B, S, D = x.shape
    x_flat = x.view(-1, D)
    hidden = se.w_up.weight.shape[0]
    w = torch.cat([cast(se.w_up, "weight", x_flat.dtype), cast(r.gate, "weight", x_flat.dtype)])
    up = F.linear(x_flat, w)
    top_scores, selected_experts, num_tokens_per_expert = route_from_logits(r, up[:, hidden:])
    order = torch.argsort(selected_experts.view(-1), stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    scores_sorted = Permute.apply(top_scores.view(-1), order, inverse)
    x_slots = x_flat if self.top_k == 1 else x_flat.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, D)
    routed_input = Permute.apply(x_slots, order, inverse)
    shared_output = se.w_down(F.relu(up[:, :hidden]).square())
    routed_output = self.experts(routed_input, num_tokens_per_expert)
    routed_output = routed_output * scores_sorted.unsqueeze(-1).to(routed_output.dtype)
    combined = torch.zeros(B * S * self.top_k, D, dtype=routed_output.dtype, device=routed_output.device)
    combined[order] = routed_output
    output = combined.view(B * S, self.top_k, D).sum(dim=1)
    output = output + shared_output
    return output.view(B, S, D)


def stack_forward(self, x):
    """Session C: the three accepted changes together. Fused dispatch and combine (Permute both ways), top-1 by
    argmax, and the router's logits from the shared expert's first matmul. If the shared expert is FP8 that matmul
    can't take the router's rows, so the router keeps its own matmul (still argmax, still fused)."""
    from nanochat.fp8 import Float8Linear
    se, r = self.shared_expert, self.router
    B, S, D = x.shape
    x_flat = x.view(-1, D)
    if isinstance(se.w_up, Float8Linear):
        top_scores, selected_experts, num_tokens_per_expert = route_from_logits(r, r.gate(x_flat), argmax=True)
        shared_output = se(x_flat)
    else:
        hidden = se.w_up.weight.shape[0]
        w = torch.cat([cast(se.w_up, "weight", x_flat.dtype), cast(r.gate, "weight", x_flat.dtype)])
        up = F.linear(x_flat, w)
        top_scores, selected_experts, num_tokens_per_expert = route_from_logits(r, up[:, hidden:], argmax=True)
        shared_output = se.w_down(F.relu(up[:, :hidden]).square())
    order = torch.argsort(selected_experts.view(-1), stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    scores_sorted = Permute.apply(top_scores.view(-1), order, inverse)
    x_slots = x_flat if self.top_k == 1 else x_flat.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, D)
    routed_input = Permute.apply(x_slots, order, inverse)
    routed_output = self.experts(routed_input, num_tokens_per_expert)
    routed_output = routed_output * scores_sorted.unsqueeze(-1).to(routed_output.dtype)
    combined = Permute.apply(routed_output, inverse, order)
    output = combined if self.top_k == 1 else combined.view(B * S, self.top_k, D).sum(dim=1)
    output = output + shared_output
    return output.view(B, S, D)


# variant: (MoE.forward, TopKRouter.forward, ExpertGroup.forward)
PARTS = {"reference": (reference_forward, ROUTER_PINNED, EXPERTS_PINNED),
         "exact": (MoE.forward, ROUTER_PINNED, EXPERTS_PINNED),
         "fused": (fused_forward, ROUTER_PINNED, EXPERTS_PINNED),
         "top1max": (MoE.forward, router_top1max, EXPERTS_PINNED),
         "router_shared": (router_shared_forward, ROUTER_PINNED, EXPERTS_PINNED),
         "stack": (stack_forward, router_top1max, EXPERTS_PINNED)}


def use(variant, forced=False):
    """Install a variant's three pieces. forced: route every token as FORCED says (plan A5)."""
    moe_forward, router, experts = PARTS[variant]
    MoE.forward = moe_forward
    TopKRouter.forward = router_forced if forced and router is ROUTER_PINNED else router
    ExpertGroup.forward = experts


# -----------------------------------------------------------------------------
# Shapes

def shapes(smoke, depth=16):
    if smoke:
        return dict(device="cpu", n_layer=2, n_embd=128, n_head=2, B=2, S=64, vocab=None, dtype=torch.float32, depth=depth)
    return dict(device="cuda", **model_shape(depth), B=OVERRIDES["device_batch_size"] or DEPTH_DEFAULTS[depth]["device_batch_size"], S=2048, vocab=None,
                dtype=torch.bfloat16, depth=depth)


def make_layer(sh, seed=0):
    from nanochat.gpt import GPTConfig
    config = GPTConfig(n_layer=1, n_head=sh["n_head"], n_kv_head=sh["n_head"], n_embd=sh["n_embd"], num_experts=8, top_k=1)
    torch.manual_seed(seed)
    with torch.device(sh["device"]):
        moe = MoE(config)
    for p in moe.parameters():
        torch.nn.init.normal_(p, std=0.02)
    moe.router.expert_bias.normal_(std=0.02)
    return moe


def layer_run(moe, x, g):
    x = x.clone().requires_grad_(True)
    moe.zero_grad(set_to_none=True)
    out = moe(x)
    out.backward(g)
    return out.detach(), x.grad, {n: p.grad.clone() for n, p in moe.named_parameters()}


def compare(a, b):
    """(bit-identical?, largest absolute difference) over output, input grad and param grads."""
    pairs = [(a[0], b[0]), (a[1], b[1])] + [(a[2][n], b[2][n]) for n in a[2]]
    same = all(torch.equal(u, v) for u, v in pairs)
    worst = max((u.float() - v.float()).abs().max().item() for u, v in pairs)
    return same, worst


# -----------------------------------------------------------------------------
# 1. verify

def verify(sh):
    out = {}
    moe = make_layer(sh)
    x = torch.randn(sh["B"], sh["S"], sh["n_embd"], device=sh["device"]).to(sh["dtype"])
    g = torch.randn_like(x)
    for compiled in (False, True):
        results = {}
        for v in VARIANTS:
            torch._dynamo.reset()
            use(v)
            m = torch.compile(moe, dynamic=False) if compiled else moe
            results[v] = layer_run(m, x, g)
        key = "compiled" if compiled else "eager"
        out[f"layer_{key}_exact_identical"], out[f"layer_{key}_exact_maxdiff"] = compare(results["exact"], results["reference"])
        out[f"layer_{key}_fused_identical"], out[f"layer_{key}_fused_maxdiff"] = compare(results["fused"], results["reference"])
    use("exact")
    return out


def verify_training(steps=3):
    """Compiled training steps of the depth-16 MoE model on the same data: reference twice, then exact.
    Flash Attention's backward is not deterministic on GPU, so reference vs reference is the control:
    exact vs reference only means something if the control is identical."""
    runs = [run_worker("train_hash", config(v), steps=steps) for v in ("reference", "reference", "exact")]
    ref, ref2, exact = runs
    loss_diff = lambda a, b: max(abs(x - y) for x, y in zip(a["losses"], b["losses"]))
    return dict(train_control_identical=ref["hash"] == ref2["hash"], train_weights_identical=ref["hash"] == exact["hash"],
                train_loss_diff_control=loss_diff(ref, ref2), train_loss_diff_exact=loss_diff(ref, exact),
                train_losses=dict(reference=ref["losses"], reference_again=ref2["losses"], exact=exact["losses"]))


# -----------------------------------------------------------------------------
# 2. layer timing

def time_layer(sh, iters):
    moe = make_layer(sh)
    x = torch.randn(sh["B"], sh["S"], sh["n_embd"], device=sh["device"]).to(sh["dtype"])
    g = torch.randn_like(x)
    out = {}
    for v in VARIANTS:
        torch._dynamo.reset()
        use(v)
        m = torch.compile(moe, dynamic=False)
        for _ in range(5):
            layer_run(m, x, g)
        if sh["device"] == "cuda":
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            times = []
            for _ in range(iters):
                start.record()
                layer_run(m, x, g)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
        else:
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                layer_run(m, x, g)
                times.append((time.perf_counter() - t0) * 1000)
        out[v] = statistics.median(times)
    use("exact")
    return out


# -----------------------------------------------------------------------------
# Part "weight-cache"

CACHE_MODES = ("off", "eager", "compiled")
CACHE_CONFIGS = (("dense", False), ("exact", False), ("dense", True), ("exact", True)) # (model, fp8)


def modes(fp8):
    """Refresh modes to run: eager refresh is BF16-only under a compiled model (see nanochat/weight_cache.py)."""
    return tuple(c for c in CACHE_MODES if not (fp8 and c == "eager"))


def verify_cache_layers(sh):
    """Single layers, compiled forward + backward, cache off vs on (compiled refresh, as the model is
    compiled). No Flash Attention here, so nothing nondeterministic: these should be bit-identical."""
    from nanochat import weight_cache
    from nanochat.fp8 import Float8Linear
    def linear_fp8(): # not square, so a transposition mix-up can't go unnoticed
        torch.manual_seed(0)
        return Float8Linear.from_float(torch.nn.Linear(sh["n_embd"], 4 * sh["n_embd"], bias=False, device=sh["device"]))
    out_dims = dict(moe_bf16=sh["n_embd"], moe_fp8_shared=sh["n_embd"], linear_fp8=4 * sh["n_embd"])
    builders = dict(moe_bf16=lambda: make_layer(sh), moe_fp8_shared=lambda: fp8_convert(make_layer(sh)), linear_fp8=linear_fp8)
    use("exact")
    # activations in the compute dtype, as in training: a cache in another dtype would never be read
    from nanochat.common import COMPUTE_DTYPE
    x = torch.randn(sh["B"], sh["S"], sh["n_embd"], device=sh["device"]).to(COMPUTE_DTYPE)
    out = {}
    for name, build in builders.items():
        g = torch.randn(sh["B"], sh["S"], out_dims[name], device=sh["device"]).to(COMPUTE_DTYPE)
        results = []
        for cached in (False, True):
            torch._dynamo.reset()
            m = build()
            if cached:
                out[f"cache_layer_{name}_tensors"] = weight_cache.enable(m, compile_refresh=True)[0]
            # CPU inductor crashes on some FP8 graphs ("stack smashing detected"), cache on or off:
            # the CPU smoke run captures those with aot_eager instead. The GPU always uses inductor.
            backend = "aot_eager" if sh["device"] == "cpu" and "fp8" in name else "inductor"
            results.append(layer_run(torch.compile(m, dynamic=False, backend=backend), x, g))
        out[f"cache_layer_{name}_identical"], out[f"cache_layer_{name}_maxdiff"] = compare(*results)
    return out


def verify_cache_training(steps=3):
    """Compiled training steps on the same data, cache off vs eager vs compiled refresh, per model and
    precision. Flash Attention's backward may not be deterministic, so dense bf16 runs twice as a control."""
    def run(variant, fp8, cache):
        return run_worker("train_hash", config(variant, fp8="all" if fp8 else "none", cache=cache), steps=steps)
    loss_diff = lambda a, b: max(abs(x - y) for x, y in zip(a["losses"], b["losses"]))
    out = {}
    for variant, fp8 in CACHE_CONFIGS:
        runs = {c: run(variant, fp8, c) for c in modes(fp8)}
        if (variant, fp8) == CACHE_CONFIGS[0]:
            again = run(variant, fp8, "off")
            out["cache_train_control_identical"] = again["hash"] == runs["off"]["hash"]
            out["cache_train_loss_diff_control"] = loss_diff(again, runs["off"])
        for c in modes(fp8)[1:]:
            out[f"cache_train_{tag(variant, fp8)}_{c}_identical"] = runs[c]["hash"] == runs["off"]["hash"]
            out[f"cache_train_{tag(variant, fp8)}_{c}_loss_diff"] = loss_diff(runs[c], runs["off"])
    return out


def run_weight_cache_part(args, sh):
    report = {"verify": verify_cache_layers(sh)}
    if not args.smoke:
        report["verify"].update(verify_cache_training())
        report["step"] = time_configs([config(variant, fp8="all" if fp8 else "none", cache=c)
                                       for variant, fp8 in CACHE_CONFIGS for c in modes(fp8)], args)
    with open(os.path.join(args.out_dir, "report_weight_cache.json"), "w") as f:
        json.dump(report, f, indent=2)

    vr = report["verify"]
    print("\nVerification (strict check: is cache on bit-identical to cache off?):")
    for name in ("moe_bf16", "moe_fp8_shared", "linear_fp8"):
        print(f"  layer {name:<15} identical: {vr[f'cache_layer_{name}_identical']} (max diff {vr[f'cache_layer_{name}_maxdiff']:.1e}, "
              f"{vr[f'cache_layer_{name}_tensors']} weights cached)")
    if "cache_train_control_identical" in vr:
        print(f"  training control (dense bf16, cache off twice) identical: {vr['cache_train_control_identical']} "
              f"(loss diff {vr['cache_train_loss_diff_control']:.1e})")
        for variant, fp8 in CACHE_CONFIGS:
            for c in modes(fp8)[1:]:
                k = f"cache_train_{tag(variant, fp8)}_{c}"
                print(f"  training {tag(variant, fp8):<10} {c:<8} identical: {vr[k + '_identical']} (loss diff {vr[k + '_loss_diff']:.1e})")
    if "step" in report:
        st = report["step"]
        print("\nFull training step, median ms (change vs cache off):")
        for variant, fp8 in CACHE_CONFIGS:
            off = st[tag(variant, fp8)]["ms_per_step"]
            print(f"  {tag(variant, fp8):<10}" + "".join(f"  {c}: {st[tag(variant, fp8, c)]['ms_per_step']:8.1f} ({st[tag(variant, fp8, c)]['ms_per_step'] - off:+6.1f})"
                                                       for c in modes(fp8)))
        print("\nMoE slowdown vs dense (S), per precision and cache setting:")
        for fp8 in (False, True):
            print(f"  {'fp8' if fp8 else 'bf16':<5}" + "".join(
                f"  {c}: {st[tag('exact', fp8, c)]['ms_per_step'] / st[tag('dense', fp8, c)]['ms_per_step']:.4f}x" for c in modes(fp8)))
    layers_ok = all(vr[f"cache_layer_{n}_identical"] for n in ("moe_bf16", "moe_fp8_shared", "linear_fp8"))
    training_broken = vr.get("cache_train_control_identical") and not all(v for k, v in vr.items() if k.startswith("cache_train_") and k.endswith("_identical"))
    if not layers_ok or training_broken:
        print("\nNOTE: the cache is not bit-identical here. The study's rule (Section 9) allows normal rounding:\n"
              "run --part=rounding to judge, and don't adopt it until that passes.")


# -----------------------------------------------------------------------------
# Part "rounding"

ROUNDING_FACTOR = 1.25 # a change may differ from current-compiled by up to 1.25x current's own compile-vs-eager difference
REL_FLOOR = 2.0 ** -8  # one bf16 unit roundoff: about what one extra bf16 rounding of a tensor costs, in norm
ABS_FLOOR = 2.0 ** -6  # share of the tensor's largest magnitude any single element may move


def bf16_steps(a, b):
    """Elementwise |a - b| in units of the bf16 spacing at max(|a|, |b|): 1.0 = one bf16 rounding step."""
    a, b = a.float(), b.float()
    mag = torch.maximum(a.abs(), b.abs()).clamp_min(torch.finfo(torch.bfloat16).tiny)
    spacing = torch.exp2(torch.floor(torch.log2(mag)) - 7) # bf16 keeps 7 explicit fraction bits
    return (a - b).abs() / spacing


def tensor_diffs(a, b):
    """Per named tensor (output, input grad, param grads): relative difference, max bf16 steps, share differing."""
    named = {"output": (a[0], b[0]), "grad_input": (a[1], b[1])}
    named.update({"grad_" + n: (a[2][n], b[2][n]) for n in a[2]}) # names already stripped of the compile prefix
    out = {}
    for n, (u, v) in named.items():
        u, v = u.float(), v.float()
        steps = bf16_steps(u, v)
        out[n] = dict(rel=((u - v).norm() / v.norm().clamp_min(1e-30)).item(), max_steps=steps.max().item(),
                      share_differing=(u != v).float().mean().item(), max_abs=(u - v).abs().max().item(), magnitude=v.abs().max().item())
    return out


def strip(r):
    """layer_run result with the compiled-module prefix removed from param names."""
    return (r[0], r[1], {n.removeprefix("_orig_mod."): t for n, t in r[2].items()})


def judge(change, envelope):
    """PASS if every tensor is within the envelope or the floors, both in norm and elementwise (see the docstring)."""
    verdicts = {}
    for n, c in change.items():
        e = envelope[n]
        ok_rel = c["rel"] <= max(ROUNDING_FACTOR * e["rel"], REL_FLOOR)
        ok_abs = c["max_abs"] <= max(ROUNDING_FACTOR * e["max_abs"], ABS_FLOOR * c["magnitude"])
        verdicts[n] = ok_rel and ok_abs
    return all(verdicts.values()), verdicts


def rounding_case(build, x, g, variants, backend="inductor", truth_build=None):
    """variants: {name: setup(module, forced) -> None}, the first being the current code. Returns envelope, control
    and changes. With truth_build (the same layer, unconverted), also each version's accuracy against fp32 with
    every token routed the same way (plan A5)."""
    def run(setup, compiled, forced=False):
        torch._dynamo.reset()
        m = build()
        setup(m, forced)
        try:
            return strip(layer_run(torch.compile(m, dynamic=False, backend=backend) if compiled else m, x, g))
        finally:
            use("exact")
    names = list(variants)
    cur = variants[names[0]]
    cur_eager, cur_comp, cur_comp2 = run(cur, False), run(cur, True), run(cur, True)
    res = dict(envelope=tensor_diffs(cur_comp, cur_eager), control=tensor_diffs(cur_comp2, cur_comp),
               control_identical=compare(cur_comp2, cur_comp)[0], changes={})
    for n in names[1:]:
        d = tensor_diffs(run(variants[n], True), cur_comp)
        passed, per = judge(d, res["envelope"])
        res["changes"][n] = dict(diffs=d, passed=passed, per_tensor=per)
    if truth_build is not None:
        m = build()
        FORCED["selected"] = pinned_routes(m, x) if hasattr(m, "router") else None
        try:
            truth = fp32_truth(truth_build, x, g)
            errors = {n: relative_errors(run(variants[n], True, forced=True), truth) for n in names}
        finally:
            FORCED["selected"] = None
        res["accuracy"] = {"current": errors[names[0]], "changes": {}}
        for n in names[1:]:
            ratio = {t: errors[n][t] / max(errors[names[0]][t], 1e-30) for t in errors[n]}
            res["accuracy"]["changes"][n] = dict(errors=errors[n], ratio=ratio, passed=all(v <= ACCURACY_FACTOR for v in ratio.values()))
    return res


# -----------------------------------------------------------------------------
# Accuracy against fp32 (plan A5)

ACCURACY_FACTOR = 1.10 # per tensor, a change's error against fp32 may be at most 10% above the current code's


def pinned_routes(moe, x):
    """The pinned router's choice for x (eager, as trained), used to route every version the same way."""
    use("exact")
    with torch.no_grad():
        return moe.router(x.reshape(-1, x.shape[-1]))[1].clone()


def experts_loop_fp32(self, x, num_tokens_per_expert):
    return run_experts_for_loop(cast(self, "w_up", x.dtype), cast(self, "w_down", x.dtype), x, num_tokens_per_expert)


def fp32_truth(build_fp32, x, g):
    """The layer in fp32 without TF32, experts through the per-expert loop, routes from FORCED."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        use("reference", forced=True)
        ExpertGroup.forward = experts_loop_fp32
        torch._dynamo.reset()
        return strip(layer_run(build_fp32(), x.float(), g.float()))
    finally:
        torch.set_float32_matmul_precision(prev)
        use("exact")


def relative_errors(r, truth):
    """norm(version - fp32) / norm(fp32) per named tensor."""
    named = {"output": (r[0], truth[0]), "grad_input": (r[1], truth[1])}
    named.update({"grad_" + n: (r[2][n], truth[2][n]) for n in r[2]})
    return {n: ((u.float() - v.float()).norm() / v.float().norm().clamp_min(1e-30)).item() for n, (u, v) in named.items()}


def routing_agreement(sh, x, batches=8):
    """Route-level checks the layer comparison can't show. top1max: does argmax pick topk's expert? router_shared:
    how many tokens change expert when the gate comes from the shared expert's matmul? Eager, bf16, biases spread
    as in a trained router (std 0.1); input scaled 1x to 4x so some sigmoid scores saturate."""
    m = make_layer(sh)
    m.router.expert_bias.normal_(std=0.1)
    se, r = m.shared_expert, m.router
    out = dict(tokens=0, top1max_mismatch=0, exact_ties=0, router_shared_flips=0)
    with torch.no_grad():
        for i in range(batches):
            xf = (x * (1 + i % 4)).reshape(-1, x.shape[-1])
            scores = torch.sigmoid(r.gate(xf).float())
            biased = scores + r.expert_bias
            top2 = torch.topk(biased, k=2, dim=-1).values
            out["exact_ties"] += int((top2[:, 0] == top2[:, 1]).sum())
            out["top1max_mismatch"] += int((biased.argmax(-1) != torch.topk(biased, 1, dim=-1)[1].squeeze(-1)).sum())
            hidden = se.w_up.weight.shape[0]
            up = F.linear(xf, torch.cat([cast(se.w_up, "weight", xf.dtype), cast(r.gate, "weight", xf.dtype)]))
            fused = torch.sigmoid(up[:, hidden:].float()) + r.expert_bias
            out["router_shared_flips"] += int((fused.argmax(-1) != biased.argmax(-1)).sum())
            out["tokens"] += xf.shape[0]
    return out


def fp8_scale_check(sh, layers, n_random=64):
    """Direct test: torch.compile(_to_fp8) vs eager _to_fp8 on the same weight. Mismatched scales or bytes would
    explain the weight cache's FP8 difference when its refresh runs eagerly but the uncached path is compiled."""
    from nanochat.fp8 import Float8Linear, _to_fp8
    backend = "aot_eager" if sh["device"] == "cpu" else "inductor"
    compiled = torch.compile(_to_fp8, dynamic=False, backend=backend)
    weights = [m.weight.detach() for layer in layers for m in layer.modules() if isinstance(m, Float8Linear)]
    gen = torch.Generator(device=sh["device"]).manual_seed(0)
    weights += [torch.randn(2 * sh["n_embd"], sh["n_embd"], device=sh["device"], generator=gen) * (0.005 + 0.05 * i / n_random)
                for i in range(n_random)]
    scale_mismatch = byte_mismatch = 0
    bytes_differing = []
    for w in weights:
        e8, einv = _to_fp8(w, torch.float8_e4m3fn)
        c8, cinv = compiled(w, torch.float8_e4m3fn)
        if not torch.equal(einv, cinv):
            scale_mismatch += 1
        diff = (e8.view(torch.uint8) != c8.view(torch.uint8)).float().mean().item()
        if diff > 0:
            byte_mismatch += 1
            bytes_differing.append(diff)
    return dict(weights=len(weights), scale_mismatch=scale_mismatch, byte_mismatch=byte_mismatch,
                max_share_bytes_differing=max(bytes_differing, default=0.0))


def run_rounding_part(args, sh):
    from nanochat import weight_cache
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.fp8 import Float8Linear
    x = torch.randn(sh["B"], sh["S"], sh["n_embd"], device=sh["device"]).to(COMPUTE_DTYPE)
    g = torch.randn_like(x)
    report = {}
    # Dispatch rewrite: the forward is a class attribute, so each variant's setup swaps it
    report["dispatch"] = rounding_case(lambda: make_layer(sh), x, g,
                                       {v: (lambda m, forced, v=v: use(v, forced)) for v in ALL_VARIANTS},
                                       truth_build=lambda: make_layer(sh))
    report["routing"] = routing_agreement(sh, x)
    use("exact")
    # Weight cache
    def linear(): # one plain Linear; linear_fp8 converts this same layer
        torch.manual_seed(0)
        return torch.nn.Linear(sh["n_embd"], 4 * sh["n_embd"], bias=False, device=sh["device"])
    def linear_fp8():
        return Float8Linear.from_float(linear())
    cache_variants = {"off": lambda m, forced: use("exact", forced),
                      "eager_refresh": lambda m, forced: (use("exact", forced), weight_cache.enable(m)),
                      "compiled_refresh": lambda m, forced: (use("exact", forced), weight_cache.enable(m, compile_refresh=True))}
    for name, build, truth, out_dim in (("moe_bf16", lambda: make_layer(sh), lambda: make_layer(sh), sh["n_embd"]),
                                        ("moe_fp8_shared", lambda: fp8_convert(make_layer(sh)), lambda: make_layer(sh), sh["n_embd"]),
                                        ("linear_fp8", linear_fp8, linear, 4 * sh["n_embd"])):
        gg = torch.randn(sh["B"], sh["S"], out_dim, device=sh["device"]).to(COMPUTE_DTYPE)
        # CPU inductor crashes on some FP8 graphs ("stack smashing detected"), cache on or off; the GPU uses inductor
        backend = "aot_eager" if sh["device"] == "cpu" and "fp8" in name else "inductor"
        report[f"cache_{name}"] = rounding_case(build, x, gg, cache_variants, backend, truth_build=truth)
    report["fp8_scales"] = fp8_scale_check(sh, [fp8_convert(make_layer(sh)), linear_fp8()])
    with open(os.path.join(args.out_dir, "report_rounding.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nRounding check. PASS = every tensor within {ROUNDING_FACTOR}x the current code's own compiled-vs-eager difference"
          f"\n(the envelope) or the floors: relative {REL_FLOOR:.1e} in norm, and {ABS_FLOOR:.1e} of the tensor's magnitude per element."
          "\nRelative differences are norm(diff) / norm(current). bf16 steps are diagnostic only (inflated where values cancel).")
    for case, r in report.items():
        if case in ("fp8_scales", "routing"):
            continue
        print(f"\n{case}: current code compiled twice identical: {r['control_identical']}")
        for n, ch in r["changes"].items():
            print(f"  {n}: {'PASS' if ch['passed'] else 'FAIL'}")
            for t, d in ch["diffs"].items():
                e = r["envelope"][t]
                if d["max_abs"] > 0 or not ch["per_tensor"][t]:
                    print(f"    {t:<34} rel {d['rel']:.1e} (envelope {e['rel']:.1e})  max {d['max_steps']:.1f} bf16 steps"
                          f"  {d['share_differing']:.2%} of elements differ  max abs {d['max_abs']:.1e} at magnitude up to {d['magnitude']:.1e}"
                          + ("" if ch["per_tensor"][t] else "  <-- outside"))
        if "accuracy" in r:
            acc = r["accuracy"]
            worst_cur = max(acc["current"].values())
            print(f"  accuracy against fp32, same routes (PASS = every tensor's error at most {ACCURACY_FACTOR}x the current code's;"
                  f" current code's largest error {worst_cur:.1e}):")
            for n, ch in acc["changes"].items():
                t, ratio = max(ch["ratio"].items(), key=lambda kv: kv[1])
                print(f"    {n:<18} {'PASS' if ch['passed'] else 'FAIL'}  worst ratio {ratio:.3f} ({t}),"
                      f" best {min(ch['ratio'].values()):.3f}")
    ra = report["routing"]
    print(f"\nRouting, {ra['tokens']:,} tokens, eager bf16: top1max picks a different expert from topk for {ra['top1max_mismatch']}"
          f" ({ra['exact_ties']} exact ties); router_shared changes the expert for {ra['router_shared_flips']}.")
    f8 = report["fp8_scales"]
    print(f"\nFP8 quantization, eager vs compiled, {f8['weights']} weights: scale differs for {f8['scale_mismatch']}, "
          f"bytes differ for {f8['byte_mismatch']} (at most {f8['max_share_bytes_differing']:.2%} of a weight's bytes)")


# -----------------------------------------------------------------------------
# 3 and 4. full training steps, in a worker process per variant

FP8_SCOPE_MATCH = {"attention": lambda fqn: ".attn." in fqn or fqn.startswith("attn."),
                   "shared": lambda fqn: "shared_expert" in fqn,
                   "mlp": lambda fqn: ".mlp.c_fc" in fqn or ".mlp.c_proj" in fqn,
                   "lm_head": lambda fqn: fqn == "lm_head"}


def enable_fp8_experts(model):
    """Routed experts through FP8 grouped matmuls (prototype, nanochat/fp8_experts.py)."""
    from nanochat import fp8_experts
    return fp8_experts.enable(model)


def fp8_convert(model, scope="all"):
    """Convert Linear layers to Float8Linear with base_train's --fp8 filter. scope "all" is base_train --fp8;
    a comma list of FP8_SCOPES converts only those layers (the per-layer-type ablation)."""
    import torch.nn as nn
    from nanochat.fp8 import convert_to_float8_training
    scopes = None if scope == "all" else scope.split(",")
    def keep(mod, fqn):
        eligible = (isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0
                    and min(mod.in_features, mod.out_features) >= 128)
        return eligible and (scopes is None or any(FP8_SCOPE_MATCH[x](fqn) for x in scopes))
    convert_to_float8_training(model, module_filter_fn=keep)
    return model


def tag(variant, fp8=False, cache="off"):
    """Tag for the dispatch and weight-cache parts: base_train --fp8 or not, depth 16."""
    return config_tag(config(variant, fp8="all" if fp8 else "none", cache=cache))


def set_deterministic():
    """Plan A6, a measuring tool only: make the nondeterministic kernels deterministic, nothing else. warn_only
    leaves ops without a deterministic version running (and warns), e.g. histc, whose counts are exact anyway."""
    import nanochat.flash_attention as fa
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") # before the first cuBLAS call
    torch.use_deterministic_algorithms(True, warn_only=True)
    fa.DETERMINISTIC = fa.fa3_supports_deterministic()
    return fa.DETERMINISTIC


def build_training(c):
    from nanochat.common import compute_init
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer
    if c.get("deterministic"):
        set_deterministic()
    *_, device = compute_init("cuda" if c["depth"] != 2 else "cpu", seed=42)
    seq = SEQ_LEN.get(c["depth"], 2048)
    cuda_sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.recompile_limit = 16
    if c.get("mem_budget") is not None: # the compiler saves at most this share of its default activations, recomputing the rest
        import torch._functorch.config as functorch_config
        functorch_config.activation_memory_budget = c["mem_budget"]
    import nanochat.moe as moe_module
    moe_module.RECOMPUTE_ACT = c.get("recompute_act", False) # the experts' relu^2 recomputed in backward (--moe-recompute-act)
    assert not (c.get("recompute_act") and c["fp8_experts"]), "the recompute is not wired into the FP8 experts' forward"
    tokenizer = get_tokenizer()
    variant, cache, device_batch_size = c["variant"], c["cache"], c["device_batch_size"]
    moe = {} if variant == "dense" else dict(num_experts=8, top_k=1)
    if variant in ("port", "port-exact"): # Step 4: the stack as ported into moe.py (--moe-fast), with the Part B options;
        # port-exact leaves out router_shared (--moe-no-router-shared), the one part that rounds differently
        moe.update(moe_fast=True, moe_count_sort=c.get("count_sort", False), moe_router_shared=variant == "port")
        use("exact") # the classes as they are, no bench patches
    elif variant != "dense":
        use(variant)
    shape = model_shape(c["depth"])
    gpt_config = GPTConfig(sequence_len=seq, vocab_size=tokenizer.get_vocab_size(), n_layer=shape["n_layer"],
                           n_head=shape["n_head"], n_kv_head=c.get("kv_heads", shape["n_head"]), n_embd=shape["n_embd"], **moe)
    with torch.device("meta"):
        orig_model = GPT(gpt_config)
    orig_model.to_empty(device=device)
    orig_model.init_weights()
    if c["fp8"] != "none":
        fp8_convert(orig_model, c["fp8"])
    if c["fp8_experts"]:
        enable_fp8_experts(orig_model)
    if cache != "off" or c["fp8_experts"]: # same order as base_train: after FP8 conversion, before compile
        from nanochat import weight_cache
        # FP8 experts quantize their weights only in the refresh, so compiling it is for speed (CPU: eager, as
        # CPU inductor crashes on FP8 graphs)
        weight_cache.enable(orig_model, compile_refresh=cache == "compiled" or (c["fp8_experts"] and device.type == "cuda"),
                            fused_grad=c.get("fused_grad", False))
    # CPU inductor crashes on whole-model FP8 graphs ("stack smashing detected", cache on or off), so CPU
    # plumbing runs with FP8 use aot_eager. The GPU always uses inductor.
    cpu_fp8 = device.type == "cpu" and (c["fp8"] != "none" or c["fp8_experts"])
    graphs = c.get("compile_mode", "default") == "reduce-overhead" and device.type == "cuda" # CUDA graphs (Part B)
    model = torch.compile(orig_model, dynamic=False, backend="aot_eager" if cpu_fp8 else "inductor",
                          **(dict(mode="reduce-overhead") if graphs else {}))
    optimizer = orig_model.setup_optimizer(unembedding_lr=0.008, embedding_lr=0.3, weight_decay=0.28) # base_train defaults
    if cache != "off" or c["fp8_experts"]:
        weight_cache.refresh_after_each_step(optimizer, orig_model)
    if c.get("muon_stacked"):
        optimizer.use_stacked_storage(orig_model)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, device_batch_size, seq, split="train", device=device)
    accum = c.get("accum", ACCUM)
    state = {"batch": next(loader)}

    def train_step(step, split=False):
        from torch.profiler import record_function
        sync = cuda_sync if split else (lambda: None)
        cuda_sync()
        t0 = time.time()
        loss_total = torch.zeros((), device=device)
        for _ in range(accum):
            x, y, _ = state["batch"]
            with record_function("phase:forward"):
                if graphs:
                    torch.compiler.cudagraph_mark_step_begin()
                loss = model(x, y)
                if graphs:
                    loss = loss.clone() # a CUDA graph reuses its output buffer
                sync()
            with record_function("phase:backward"):
                (loss / accum).backward()
                sync()
            loss_total += loss.detach()
            state["batch"] = next(loader)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * min(1.0, (step + 1) / 40)
            if group["kind"] == "muon":
                group["momentum"] = 0.85
        with record_function("phase:optimizer"):
            orig_model.update_moe_balancing(1e-3)
            optimizer.step()
            sync()
        model.zero_grad(set_to_none=True)
        if c.get("muon_stacked"):
            optimizer.attach_stacked_grads()
            assert optimizer.stacked_misses == 0, "muon_stacked: a gradient left its stacked buffer"
        cuda_sync()
        return (time.time() - t0) * 1000, loss_total / accum # .item() later, outside the timed region

    return orig_model, train_step


SAMPLE_PER_TENSOR = 4096 # weight coordinates kept per tensor for the divergence estimate (plan A6)


def weight_sample(model):
    """The same pseudo-random coordinates of every parameter, whatever the run: divergence between two runs is
    estimated on these (about 600k values at depth 16) instead of saving full weights."""
    out = []
    for name, p in sorted(model.named_parameters()):
        flat = p.detach().reshape(-1)
        gen = torch.Generator().manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
        idx = torch.randint(0, flat.numel(), (min(SAMPLE_PER_TENSOR, flat.numel()),), generator=gen)
        out.append(flat[idx.to(flat.device)].float().cpu())
    return torch.cat(out)


def worker_train_hash(c, steps, out_dir=None, label=None):
    orig_model, train_step = build_training(c)
    losses = [train_step(s)[1].item() for s in range(steps)]
    h = hashlib.sha256()
    for k, v in sorted(orig_model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().float().cpu().numpy().tobytes())
    result = dict(losses=losses, hash=h.hexdigest())
    if label:
        path = os.path.join(out_dir, f"weights_{label}.pt")
        torch.save(weight_sample(orig_model), path)
        result["sample"] = path
    print(json.dumps(result))


from scripts.step0_profile import classify as step0_classify


def classify_with_casts(kernel, op, dims):
    """step0_profile's components, with pure dtype conversions counted separately. Only kernels that do
    nothing but convert count: torch.compile names a fused kernel after every op in it, and most fused
    elementwise kernels (RMSNorm, the loss, activations) include a cast. Matching "_to_copy" anywhere put
    372 ms of such work in this bucket in the 2026-12-20 H100 run. dev/moe_trace_breakdown.py splits a
    trace by what each kernel does."""
    k = kernel.lower()
    if re.fullmatch(r"triton_\w+?_fused__to_copy_\d+", k) or "grouped_mm__to_copy_transpose" in k \
            or op.lower().endswith(("::_to_copy", "::copy_")):
        return "conversions and copies"
    return step0_classify(kernel, op, dims)


def worker_step(c, out_dir, profile_steps):
    from torch.profiler import ProfilerActivity, profile
    from nanochat.flash_attention import USE_FA3
    import scripts.step0_profile as sp
    if not USE_FA3 and c["depth"] != 2:
        sys.exit("Flash Attention 3 did not load, so timings would not describe the real training step.")
    _, train_step = build_training(c)
    warmup, timed = c["warmup"], c["timed"]
    ms = [train_step(s)[0] for s in range(warmup + timed)][warmup:]
    gib = lambda f: round(f() / 2**30, 2) if torch.cuda.is_available() else None
    result = dict(config=c, ms_per_step=statistics.median(ms), ms_min=min(ms), ms_max=max(ms),
                  tokens_per_step=c.get("accum", ACCUM) * c["device_batch_size"] * SEQ_LEN.get(c["depth"], 2048),
                  peak_allocated_gib=gib(torch.cuda.max_memory_allocated), peak_reserved_gib=gib(torch.cuda.max_memory_reserved))
    if profile_steps:
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        with profile(activities=activities, record_shapes=True) as prof:
            for i in range(PROFILED_STEPS):
                train_step(warmup + timed + i, split=True)
        path = os.path.join(out_dir, f"trace_{config_tag(c)}.json.gz")
        prof.export_chrome_trace(path)
        with gzip.open(path, "rt") as f:
            events = json.load(f)["traceEvents"]
        sp.classify = classify_with_casts # same summary, with dtype conversions counted separately
        table, top = sp.summarize(events, PROFILED_STEPS)
        result["kernel_ms_per_step"] = table
        result["top_kernels"] = top
    with open(os.path.join(out_dir, f"step_{config_tag(c)}.json"), "w") as f:
        json.dump(result, f, indent=2)


class WorkerFailed(RuntimeError):
    """A worker process exited with an error. The message has its name, exit code and last error line."""


FAIL_TAG_ENV = "MOE_BENCH_FAIL_TAG" # tests only: a worker whose config tag equals this value fails at start


def run_worker(kind, c, out_dir="run_records/moe_speed", steps=3, profile=False, label=None):
    """Run one worker in its own process (fresh compile and allocator). kind "step" returns its step_*.json,
    "train_hash" the hash and losses it prints. Its stderr and stdout go to out_dir/logs/<name>.log; on failure
    the last lines are printed and WorkerFailed is raised, so the calling part can record it and go on."""
    cmd = [sys.executable, "-m", "scripts.moe_speed_bench", f"--worker={kind}", f"--config={json.dumps(c)}",
           f"--out-dir={out_dir}", f"--steps={steps}"] + ([] if profile else ["--no-profile"]) + ([f"--label={label}"] if label else [])
    name = f"{kind}_{config_tag(c)}" + (f"_{label}" if label else "") + (f"_{steps}steps" if kind == "train_hash" else "")
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    log = os.path.join(out_dir, "logs", name + ".log")
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=f, text=True)
    with open(log) as f:
        err = f.read().splitlines()
    with open(log, "a") as f:
        f.write("\n--- stdout ---\n" + r.stdout)
    if r.returncode != 0:
        tail = err[-25:] or r.stdout.splitlines()[-25:]
        print(f"  FAILED {name} (exit {r.returncode}, {time.time() - t0:.0f} s); log {log}; last lines:\n"
              + "\n".join("    " + l for l in tail), flush=True)
        last = next((l for l in reversed(tail) if l.strip()), "")
        raise WorkerFailed(f"{name}: exit {r.returncode}: {last.strip()[:300]}")
    if kind in ("train_hash", "survey"):
        out = json.loads(r.stdout.strip().splitlines()[-1])
    elif kind == "memory":
        with open(os.path.join(out_dir, f"memory_{config_tag(c)}.json")) as f:
            out = json.load(f)
    else:
        with open(os.path.join(out_dir, f"step_{config_tag(c)}.json")) as f:
            out = json.load(f)
    print(f"  done {name} ({time.time() - t0:.0f} s)" + (f": {out['ms_per_step']:.1f} ms per step" if kind == "step" else ""), flush=True)
    return out


def attempt(fn):
    """Run one bench item; a failed worker becomes {"failed": message} instead of ending the part."""
    try:
        return fn()
    except WorkerFailed as e:
        return {"failed": str(e)}


def failed(r):
    return isinstance(r, dict) and "failed" in r


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


STEP_KEYS = ("config", "ms_per_step", "ms_runs", "spread", "tokens_per_step", "peak_allocated_gib", "peak_reserved_gib")


def step_summary(st):
    return {k: (v if failed(v) else {kk: v[kk] for kk in STEP_KEYS if kk in v}) for k, v in st.items()}


def time_configs(configs, args, reps=None, profile=True, save=None):
    """Full-step timing, each config in `reps` separate processes; only the first is profiled.
    Returns {tag: result} with ms_per_step = mean of the processes' medians and spread = max - min.
    A config whose worker fails becomes {"config", "failed"} and the rest still run; save(out) after each config."""
    reps = reps or args.reps
    out = {}
    for c in configs:
        try:
            runs = [run_worker("step", dict(c, rep=r), args.out_dir, profile=profile and r == 0 and not args.no_profile)
                    for r in range(reps)]
            res = dict(runs[0])
            res["ms_runs"] = [x["ms_per_step"] for x in runs]
            res["ms_per_step"] = statistics.mean(res["ms_runs"])
            res["spread"] = max(res["ms_runs"]) - min(res["ms_runs"])
            peaks = [x.get("peak_allocated_gib") for x in runs]
            res["peak_allocated_gib"] = max(peaks) if None not in peaks else None
        except WorkerFailed as e:
            res = {"config": c, "failed": str(e)}
        out[config_tag(c)] = res
        if save:
            save(out)
    return out


# -----------------------------------------------------------------------------
# Part "steps" (plan B3): full training steps for every candidate, with repeats and profiles

ADOPT_SAVING = 0.01 # C1 timing: a change must save at least 1% of the pinned step beyond the spread between repeats


# -----------------------------------------------------------------------------
# Part "partb" (Step 4 speed session, Part B): the stack as ported (--moe-fast) and the agent's ideas from
# run_records/tune/papers/STACK_IDEAS.md that keep outputs bit-identical: counting sort, fused cast-and-accumulate
# of the expert weight gradients, CUDA graphs. Timing against the port, and bit-identity by deterministic training.

PARTB_ITEMS = (("dense", {}), ("stack", {}), ("port", {}), ("port-exact", {}), ("port", dict(count_sort=True)), ("port", dict(fused_grad=True)),
               ("port", dict(compile_mode="reduce-overhead")), ("port", dict(count_sort=True, fused_grad=True)))


def run_partb_part(args, sh):
    d = args.depth
    cfg = lambda v, kw, **extra: config(v, depth=d, cache="compiled", **kw, **extra)
    path = os.path.join(args.out_dir, f"report_partb_d{d}.json")
    rep = {}
    save = lambda: dump(rep, path)
    st = time_configs([cfg(v, kw) for v, kw in PARTB_ITEMS], args, save=lambda out: (rep.update(timing=step_summary(out)), save()))
    # Bit-identity: 3 deterministic steps each, hashes of all weights; the port twice is the control
    det = lambda v, kw: attempt(lambda: run_worker("train_hash", cfg(v, kw, deterministic=True), args.out_dir, steps=3))
    ctrl = [det("port", {}), det("port", {})]
    rep["control_repeatable"] = None if any(failed(r) for r in ctrl) else ctrl[0]["hash"] == ctrl[1]["hash"]
    rep["identical"] = {}
    for v, kw in PARTB_ITEMS[1:]:
        if (v, kw) == ("port", {}):
            continue
        r = det(v, kw)
        rep["identical"][config_tag(cfg(v, kw))] = r if failed(r) or failed(ctrl[0]) else dict(
            identical=r["hash"] == ctrl[0]["hash"], loss_diff=max(abs(x - y) for x, y in zip(r["losses"], ctrl[0]["losses"])))
        save()
    tag = lambda v, kw: config_tag(cfg(v, kw))
    dense, port = st[tag("dense", {})], st[tag("port", {})]
    tokens = next((r["tokens_per_step"] for r in st.values() if not failed(r)), 0)
    print(f"\nPart B, depth {d}, {tokens:,} tokens per step, weight cache (compiled) everywhere, {args.reps} processes each.")
    print(f"  Deterministic control (the port twice) repeatable: {rep['control_repeatable']}")
    print(f"  Timing bar: saves at least {ADOPT_SAVING:.0%} of the port's step beyond the larger spread.")
    print(f"  {'version':<34}{'ms':>9}{'spread':>8}{'MoE/dense':>11}{'vs port':>10}  timing   bit-identical to port")
    for v, kw in PARTB_ITEMS:
        r, name = st[tag(v, kw)], tag(v, kw)
        if failed(r):
            print(f"  {name:<34}failed: {r['failed']}")
            continue
        ratio = "" if v == "dense" or failed(dense) else f"{r['ms_per_step'] / dense['ms_per_step']:.4f}x"
        vs = v not in ("dense", "stack") and (v, kw) != ("port", {}) and not failed(port)
        saving = port["ms_per_step"] - r["ms_per_step"] if vs else 0.0
        verdict = "" if not vs else ("PASS" if saving - max(port["spread"], r["spread"]) >= ADOPT_SAVING * port["ms_per_step"] else "not met")
        ident = rep["identical"].get(name, {})
        ident = "" if not ident else ("failed" if failed(ident) else f"{ident['identical']} (loss diff {ident['loss_diff']:.2e})")
        print(f"  {name:<34}{r['ms_per_step']:>9.1f}{r['spread']:>8.1f}{ratio:>11}{(f'{-saving:+.1f}' if vs else ''):>10}  {verdict:<8} {ident}")


MSTACK_PAIRS = (("dense", {}), ("port", dict(count_sort=True, fused_grad=True)))


def run_mstack_part(args, sh):
    """Persistent stacked storage for the Muon groups (--muon-stacked, STACK_IDEAS #7), for dense and for the port
    with count sort and fused grad: timing with and without, and bit-identity of each pair by deterministic training."""
    d = args.depth
    cfg = lambda v, kw, **extra: config(v, depth=d, cache="compiled", **kw, **extra)
    items = [(v, kw) for v, base in MSTACK_PAIRS for kw in (base, dict(base, muon_stacked=True))]
    path = os.path.join(args.out_dir, f"report_mstack_d{d}.json")
    rep = {}
    save = lambda: dump(rep, path)
    st = time_configs([cfg(v, kw) for v, kw in items], args, save=lambda out: (rep.update(timing=step_summary(out)), save()))
    det = lambda v, kw: attempt(lambda: run_worker("train_hash", cfg(v, kw, deterministic=True), args.out_dir, steps=3))
    rep["identical"] = {}
    for v, base in MSTACK_PAIRS:
        a, b = det(v, base), det(v, dict(base, muon_stacked=True))
        rep["identical"][v] = (a if failed(a) else b) if failed(a) or failed(b) else dict(
            identical=a["hash"] == b["hash"], loss_diff=max(abs(x - y) for x, y in zip(a["losses"], b["losses"])))
        save()
    tag = lambda v, kw: config_tag(cfg(v, kw))
    print(f"\nMuon stacked storage, depth {d}, weight cache (compiled), {args.reps} processes each.")
    print(f"  {'version':<44}{'ms':>9}{'spread':>8}{'saved':>9}  bit-identical to the version without")
    for v, base in MSTACK_PAIRS:
        a, b = st[tag(v, base)], st[tag(v, dict(base, muon_stacked=True))]
        for kw, r in ((base, a), (dict(base, muon_stacked=True), b)):
            if failed(r):
                print(f"  {tag(v, kw):<44}failed: {r['failed']}")
                continue
            saved = a["ms_per_step"] - r["ms_per_step"] if r is b and not failed(a) else None
            ident = rep["identical"][v] if r is b else {}
            ident = "" if not ident else ("failed" if failed(ident) else f"{ident['identical']} (loss diff {ident['loss_diff']:.2e})")
            print(f"  {tag(v, kw):<44}{r['ms_per_step']:>9.1f}{r['spread']:>8.1f}{('' if saved is None else f'{saved:+.1f}'):>9}  {ident}")


def run_steps_part(args, sh):
    d = args.depth
    cfgs = [config(v, depth=d) for v in ("dense",) + ALL_VARIANTS] + [config("exact", depth=d, cache="compiled")]
    path = os.path.join(args.out_dir, f"report_steps_d{d}.json")
    st = time_configs(cfgs, args, save=lambda out: dump(step_summary(out), path))
    tag_of = lambda v, cache="off": config_tag(config(v, depth=d, cache=cache))
    dense, ref = st[tag_of("dense")], st[tag_of("reference")]
    tokens = next((r["tokens_per_step"] for r in st.values() if not failed(r)), 0)
    print(f"\nFull training steps, depth {d}, {args.reps} processes each (mean of medians, spread = max - min), "
          f"{tokens:,} tokens per step.")
    print(f"  C1 timing: saves at least {ADOPT_SAVING:.0%} of the pinned step beyond the larger spread.")
    print(f"  {'version':<26}{'ms':>9}{'spread':>8}{'MoE/dense':>11}{'vs pinned':>11}   C1 timing")
    for v, cache in [("dense", "off")] + [(v, "off") for v in ALL_VARIANTS] + [("exact", "compiled")]:
        r = st[tag_of(v, cache)]
        name = v + ("" if cache == "off" else f" + cache ({cache})")
        if failed(r):
            print(f"  {name:<26}failed: {r['failed']}")
            continue
        vs_ref = v not in ("dense", "reference") and not failed(ref)
        saving = ref["ms_per_step"] - r["ms_per_step"] if vs_ref else 0.0
        verdict = "" if not vs_ref else \
            ("PASS" if saving - max(ref["spread"], r["spread"]) >= ADOPT_SAVING * ref["ms_per_step"] else "not met")
        ratio = "" if v == "dense" or failed(dense) else f"{r['ms_per_step'] / dense['ms_per_step']:.4f}x"
        delta = f"{-saving:+.1f}" if vs_ref else ""
        print(f"  {name:<26}{r['ms_per_step']:>9.1f}{r['spread']:>8.1f}{ratio:>11}{delta:>11}   {verdict}")
    print(f"  Traces: {args.out_dir}/trace_*.json.gz (first process of each); split them with dev/moe_trace_breakdown.py.")


# -----------------------------------------------------------------------------
# Part "fp8-layers" (plan A3, B4, B5): which Linear layers does FP8 pay for, measured one type at a time

FP8_ABLATION = {"dense": ("attention", "mlp", "lm_head"), "exact": ("attention", "shared", "lm_head")}


def run_fp8_layers_part(args, sh):
    d = args.depth
    base = [config(m, depth=d, fp8=f) for m in FP8_ABLATION for f in ("none", "all")]
    single = [config(m, depth=d, fp8=f) for m in FP8_ABLATION for f in FP8_ABLATION[m]]
    path, st = os.path.join(args.out_dir, f"report_fp8_layers_d{d}.json"), {}
    def save(out):
        st.update(out)
        dump(step_summary(st), path)
    time_configs(base, args, save=save)                                  # repeats and profiles for the baselines
    time_configs(single, args, reps=1, profile=False, save=save)         # one process per single layer type
    def ms(m, f):
        r = st[config_tag(config(m, depth=d, fp8=f))]
        return None if failed(r) else r["ms_per_step"]
    def show(m, f, none):
        v = ms(m, f)
        return "failed" if v is None or none is None else f"{v - none:+8.1f} ms ({v / none - 1:+.1%})"
    tokens = next((r["tokens_per_step"] for r in st.values() if not failed(r)), 0)
    print(f"\nFP8 by layer type, depth {d}, ms per step ({tokens:,} tokens). Negative = FP8 saves time.")
    for m, label in (("dense", "Dense"), ("exact", "MoE")):
        none = ms(m, "none")
        if none is None:
            print(f"  {label}: BF16 failed: {st[config_tag(config(m, depth=d))]['failed']}")
        else:
            print(f"  {label}: BF16 {none:.1f} ms (spread {st[config_tag(config(m, depth=d))]['spread']:.1f})")
        for f in FP8_ABLATION[m]:
            print(f"    FP8 {f:<10} {show(m, f, none)}")
        singles = [ms(m, f) for f in FP8_ABLATION[m]]
        summed = f"{sum(v - none for v in singles):+.1f} ms" if none is not None and None not in singles else "n/a"
        print(f"    FP8 all        {show(m, 'all', none)}; single types summed {summed}")
    vals = [ms(m, f) for m in ("exact", "dense") for f in ("none", "all")]
    if None not in vals:
        print(f"  MoE / dense: BF16 {vals[0] / vals[2]:.4f}x, FP8 {vals[1] / vals[3]:.4f}x")


# -----------------------------------------------------------------------------
# Part "fp8-experts" (plan A4, B6): are FP8 routed experts worth building into training?

FP8X_SAVING = 0.03   # C3: at depth 24, at least 3% of the MoE step (FP8 Linear layers on) after quantization costs
FP8X_ACCURACY = 1.0  # C3: every tensor's error against fp32 no larger than a Float8Linear pair's on the same shapes


def expert_block(sh, seed=0):
    """One layer's experts at training shapes: expert-sorted tokens with the mild imbalance trained routers show."""
    from nanochat.moe import ExpertGroup
    T, D = sh["B"] * sh["S"], sh["n_embd"]
    H = round(4 * D / 2 / 128) * 128 # iso-FLOP expert hidden, top-1 plus the shared expert
    gen = torch.Generator().manual_seed(seed)
    probs = torch.softmax(torch.randn(8, generator=gen) * 0.1, 0)
    counts = torch.bincount(torch.multinomial(probs, T, replacement=True, generator=gen), minlength=8).float()
    torch.manual_seed(seed)
    def make():
        torch.manual_seed(seed)
        m = ExpertGroup(D, H, 8).to(sh["device"])
        torch.nn.init.normal_(m.w_up, std=0.02)
        torch.nn.init.normal_(m.w_down, std=0.02)
        return m
    x = torch.randn(T, D, generator=gen).to(sh["device"]).bfloat16()
    go = torch.randn(T, D, generator=gen).to(sh["device"]).bfloat16()
    return make, x, go, counts.to(sh["device"]), H


def median_ms(fn, iters):
    for _ in range(3):
        fn()
    if torch.cuda.is_available():
        times = []
        for _ in range(iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize()
            times.append(a.elapsed_time(b))
        return statistics.median(times)
    t = time.time()
    for _ in range(iters):
        fn()
    return (time.time() - t) * 1000 / iters


def experts_run(m, x, go, counts, compiled, backend="inductor"):
    """Forward and backward of an expert block; returns (step fn, result fn) for timing and for errors."""
    f = (lambda x: m(x, counts))
    if compiled:
        f = torch.compile(f, dynamic=False, backend=backend)
    def once():
        xx = x.detach().requires_grad_(True)
        m.zero_grad(set_to_none=True)
        out = f(xx)
        out.backward(go)
        return out.detach(), xx.grad, m.w_up.grad.clone(), m.w_down.grad.clone()
    return once


def fp8_experts_case(sh, iters):
    from nanochat import fp8_experts, weight_cache
    from nanochat.moe import SharedExpert
    make, x, go, counts, H = expert_block(sh)
    cpu = sh["device"] == "cpu"
    backend_fp8 = "aot_eager" if cpu else "inductor"
    names = ("output", "grad_input", "grad_w_up", "grad_w_down")
    out = dict(tokens=x.shape[0], hidden=H)
    # fp32 truth: per-expert loop, TF32 off
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        m = make()
        m.forward = lambda xx, n: run_experts_for_loop(m.w_up, m.w_down, xx, n)
        truth = experts_run(m, x.float(), go.float(), counts, False)()
    finally:
        torch.set_float32_matmul_precision(prev)
    err = lambda r: {n: ((a.float() - t.float()).norm() / t.float().norm()).item() for n, a, t in zip(names, r, truth)}
    # BF16, the pinned path
    m = make()
    torch._dynamo.reset()
    run = experts_run(m, x, go, counts, True)
    out["bf16_ms"], out["bf16_error"] = median_ms(run, iters), err(run())
    # FP8 experts, groups unaligned then aligned to 16 rows
    for align in (None, 16):
        key = f"fp8_align{align or 0}"
        fp8_experts.ALIGN = align
        try:
            m = make()
            fp8_experts.enable(m)
            weight_cache.enable(m, compile_refresh=not cpu)
            torch._dynamo.reset()
            run = experts_run(m, x, go, counts, True, backend_fp8)
            out[key] = dict(ms=median_ms(run, iters), error=err(run()),
                            refresh_ms=median_ms(lambda: weight_cache.refresh(m), iters))
        except Exception as e: # e.g. the kernel wanting aligned groups
            out[key] = dict(failed=f"{type(e).__name__}: " + str(e).split("\n")[0][:200])
            if not cpu:
                torch.cuda.empty_cache()
        finally:
            fp8_experts.ALIGN = None
    # the accuracy bar: a Float8Linear pair (the shared expert, tensorwise, as base_train --fp8) on the same tokens
    torch.manual_seed(0)
    se = SharedExpert(x.shape[1], H).to(sh["device"])
    torch.nn.init.normal_(se.w_up.weight, std=0.02); torch.nn.init.normal_(se.w_down.weight, std=0.02)
    def run_se(module, xx, g):
        xx = xx.detach().requires_grad_(True)
        module.zero_grad(set_to_none=True)
        o = module(xx); o.backward(g)
        return o.detach(), xx.grad, module.w_up.weight.grad.clone(), module.w_down.weight.grad.clone()
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        se_truth = run_se(se, x.float(), go.float())
    finally:
        torch.set_float32_matmul_precision(prev)
    fp8_convert(se)
    torch._dynamo.reset()
    se_c = torch.compile(se, dynamic=False, backend=backend_fp8)
    se_r = run_se(se_c, x, go)
    out["float8linear_error"] = {n: ((a.float() - t.float()).norm() / t.float().norm()).item() for n, a, t in zip(names, se_r, se_truth)}
    return out


def run_fp8_experts_part(args, sh):
    report, path = {}, os.path.join(args.out_dir, "report_fp8_experts.json")
    depths = (sh["depth"],) if args.smoke else (16, 24)
    for d in depths:
        shp = sh if args.smoke else shapes(False, d)
        try:
            r = fp8_experts_case(shp, iters=2 if args.smoke else 20)
        except Exception as e:
            import traceback
            traceback.print_exc()
            report[f"d{d}"] = {"failed": f"{type(e).__name__}: " + str(e).split("\n")[0][:300]}
            dump(report, path)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        best = min((k for k in ("fp8_align0", "fp8_align16") if "ms" in r[k]), key=lambda k: r[k]["ms"], default=None)
        r["best"] = best
        if best:
            per_layer = r["bf16_ms"] - r[best]["ms"]
            r["predicted_saving_ms_per_step"] = per_layer * shp["n_layer"] * ACCUM - r[best]["refresh_ms"] * shp["n_layer"]
            r["accuracy_pass"] = all(r[best]["error"][n] <= FP8X_ACCURACY * r["float8linear_error"][n] for n in r["float8linear_error"])
            ref = os.path.join(args.out_dir, f"report_fp8_layers_d{d}.json")
            if os.path.exists(ref):
                with open(ref) as f:
                    layers = json.load(f)
                moe_fp8 = layers[config_tag(config("exact", depth=d, fp8="all"))]["ms_per_step"]
                r["moe_fp8_step_ms"], r["predicted_fraction"] = moe_fp8, r["predicted_saving_ms_per_step"] / moe_fp8
        report[f"d{d}"] = r
        dump(report, path)
    d24 = report.get("d24", {})
    report["c3_pass"] = bool(d24.get("accuracy_pass") and d24.get("predicted_fraction", 0) >= FP8X_SAVING)
    if report["c3_pass"] and not args.smoke:
        st = time_configs([config("exact", depth=24, fp8="all"), config("exact", depth=24, fp8="all", fp8_experts=True)], args)
        report["d24_full_steps"] = {k: (v if failed(v) else v["ms_per_step"]) for k, v in st.items()}
    dump(report, path)

    print("\nFP8 routed experts (plan A4). Expert block of one layer, compiled forward + backward, one micro-step:")
    for d in depths:
        r = report[f"d{d}"]
        if failed(r):
            print(f"  depth {d}: failed: {r['failed']}")
            continue
        print(f"  depth {d}: {r['tokens']:,} tokens, expert hidden {r['hidden']}")
        print(f"    BF16 (pinned)       {r['bf16_ms']:8.3f} ms   error {max(r['bf16_error'].values()):.1e}")
        for k in ("fp8_align0", "fp8_align16"):
            v = r[k]
            if "ms" in v:
                print(f"    FP8, align {k[9:]:<3}     {v['ms']:8.3f} ms   error {max(v['error'].values()):.1e}   refresh {v['refresh_ms']:.3f} ms per step")
            else:
                print(f"    FP8, align {k[9:]:<3}     failed: {v['failed']}")
        print(f"    Float8Linear pair errors (the bar): " + ", ".join(f"{n} {e:.1e}" for n, e in r["float8linear_error"].items()))
        if r.get("best"):
            print(f"    Accuracy vs the bar: {'PASS' if r['accuracy_pass'] else 'FAIL'}  ("
                  + ", ".join(f"{n} {r[r['best']]['error'][n] / r['float8linear_error'][n]:.2f}x" for n in r["float8linear_error"]) + ")")
            frac = f", {abs(r['predicted_fraction']):.1%} of the {r['moe_fp8_step_ms']:.0f} ms MoE FP8 step" if "predicted_fraction" in r else \
                   " (run --part=fp8-layers at this depth first for the fraction)"
            ps = r["predicted_saving_ms_per_step"]
            print(f"    Predicted effect on the step: FP8 experts would {'save' if ps > 0 else 'COST'} {abs(ps):.1f} ms per step{frac}")
    print(f"  Rule C3 (depth 24: saving at least {FP8X_SAVING:.0%} and accuracy PASS): {'PASS' if report['c3_pass'] else 'not met'}")
    if "d24_full_steps" in report:
        print("  Full depth-24 steps, MoE with FP8 Linear layers: " + ", ".join(
            f"{k} failed: {v['failed']}" if failed(v) else f"{k} {v:.1f} ms" for k, v in report["d24_full_steps"].items()))


# -----------------------------------------------------------------------------
# Part "stack-steps" (session C): the accepted changes together, FP8 scope, and depth 24 at the training batch

SCOPE_RULE = "shared-only FP8 is recommended for MoE at this depth if its step beats FP8 everywhere by more than the larger spread"


def stack_configs(d, short=False):
    """(configs to profile, configs not profiled). The stack always runs with the compiled weight cache."""
    stack = lambda fp8="none": config("stack", depth=d, fp8=fp8, cache="compiled")
    if short:
        return [config("dense", depth=d), stack()], []
    profiled = [config("dense", depth=d)] + ([config("reference", depth=d)] if d == 16 else []) + [config("exact", depth=d), stack()]
    return profiled, [config("dense", depth=d, fp8="all"), stack("all"), stack("shared")]


def run_stack_steps_part(args, sh):
    d = args.depth
    profiled, plain = stack_configs(d, getattr(args, "short", False))
    name = config_tag(config("dense", depth=d))[len("dense"):] + ("_short" if getattr(args, "short", False) else "")
    path, st = os.path.join(args.out_dir, f"report_stack_steps{name}.json"), {}
    def save(out):
        st.update(out)
        dump(step_summary(st), path)
    time_configs(profiled, args, save=save)
    time_configs(plain, args, profile=False, save=save)
    get = lambda c: st[config_tag(c)]
    c0 = profiled[0]
    print(f"\nStacked changes (session C), depth {d}: {c0['accum']} micro-steps of {c0['device_batch_size']} x "
          f"{SEQ_LEN.get(d, 2048)} tokens = {c0['accum'] * c0['device_batch_size'] * SEQ_LEN.get(d, 2048):,} tokens per step. "
          f"{args.reps} processes each (mean of medians, spread = max - min). stack = fused + top1max + router_shared"
          " + compiled weight cache; with an FP8 shared expert the router keeps its own matmul.")
    dense = {f: get(config("dense", depth=d, fp8=f)) for f in ("none", "all") if config_tag(config("dense", depth=d, fp8=f)) in st}
    for c in profiled + plain:
        r = get(c)
        nm = config_tag(c)
        if failed(r):
            print(f"  {nm:<40}failed: {r['failed']}")
            continue
        base = dense.get("none" if c["fp8"] == "none" else "all")
        ratio = "" if c["variant"] == "dense" or base is None or failed(base) else f"{r['ms_per_step'] / base['ms_per_step']:.4f}x dense" + ("" if c["fp8"] == "none" else " FP8")
        peak = "" if r.get("peak_allocated_gib") is None else f"peak {r['peak_allocated_gib']:.1f} GiB"
        print(f"  {nm:<40}{r['ms_per_step']:9.1f} ms  spread {r['spread']:5.1f}  {ratio:<18} {peak}")
    def vs(a, b, label):
        ra, rb = st.get(config_tag(a)), st.get(config_tag(b))
        if ra is None or rb is None or failed(ra) or failed(rb):
            return
        saving = rb["ms_per_step"] - ra["ms_per_step"]
        beyond = saving - max(ra["spread"], rb["spread"])
        print(f"  {label}: {saving:+.1f} ms ({saving / rb['ms_per_step']:+.1%}); beyond the larger spread by {beyond:+.1f} ms"
              + (f" -> rule C1 {'PASS' if beyond >= ADOPT_SAVING * rb['ms_per_step'] else 'not met'}" if "pinned" in label else ""))
    stack = lambda fp8="none": config("stack", depth=d, fp8=fp8, cache="compiled")
    vs(stack(), config("reference", depth=d), "stack saves against the pinned code")
    vs(stack(), config("exact", depth=d), "stack saves against exact")
    vs(stack("shared"), stack("all"), "FP8 shared expert only, against FP8 everywhere (stack)")
    a, b = st.get(config_tag(stack("shared"))), st.get(config_tag(stack("all")))
    if a and b and not failed(a) and not failed(b):
        rec = b["ms_per_step"] - a["ms_per_step"] > max(a["spread"], b["spread"])
        print(f"  Rule ({SCOPE_RULE}): {'shared-only' if rec else 'FP8 everywhere'}")


# -----------------------------------------------------------------------------
# Part "determinism" (plan A6, B1): a measuring tool, never used for training

DIVERGENCE_FACTOR = 2.0 # fast path: a change may diverge from the pinned code by at most 2x the pinned code's own divergence
FAST_PATH_STEPS = 50
DETERMINISM_CANDIDATES = [("exact", "off"), ("fused", "off"), ("exact", "compiled")] + [(v, "off") for v in CANDIDATES] \
    + [("stack", "compiled"), ("port", "compiled"), ("port-exact", "compiled")] # port: the stack as ported into moe.py (--moe-fast)
PIN_KW = dict(count_sort=True, fused_grad=True) # the Step 4 pin: port-exact + count sort + fused grad, compiled weight cache
DETERMINISM_CANDIDATES += [("port-exact", "compiled", PIN_KW)]
# micro-batch 16 at depth 24: the pin with its relu^2 recomputed, or with the compiler's memory budget
DETERMINISM_CANDIDATES += [("port-exact", "compiled", dict(PIN_KW, recompute_act=True)), ("port-exact", "compiled", dict(PIN_KW, mem_budget=0.9))]


def candidate_label(v, cache, kw=None):
    kw = kw or {}
    return v + ("" if cache == "off" else f"_cache-{cache}") + ("_count" if kw.get("count_sort") else "") \
        + ("_fgrad" if kw.get("fused_grad") else "") + (f"_mb{kw['mem_budget']:g}" if kw.get("mem_budget") is not None else "") \
        + ("_ract" if kw.get("recompute_act") else "")


def candidates():
    """DETERMINISM_CANDIDATES as (variant, cache, options) triples."""
    return [(vc[0], vc[1], vc[2] if len(vc) > 2 else {}) for vc in DETERMINISM_CANDIDATES]


def select_candidates(spec):
    """--candidates: keep only these labels, in DETERMINISM_CANDIDATES' order; an unknown label is an error."""
    wanted = spec.split(",")
    keep = [vc for vc in DETERMINISM_CANDIDATES if candidate_label(*vc) in wanted]
    known = {candidate_label(*vc) for vc in DETERMINISM_CANDIDATES}
    assert not set(wanted) - known, f"unknown candidates {sorted(set(wanted) - known)}; known: {sorted(known)}"
    return keep


def worker_survey(c):
    """Which ops have no deterministic version? Two compiled training steps with use_deterministic_algorithms in
    warn-only mode: each such op warns. FA3 is a custom kernel torch can't see, so its support is reported apart."""
    import warnings
    import nanochat.flash_attention as fa
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, train_step = build_training(dict(c, deterministic=False))
        for s in range(2):
            train_step(s)
    msgs = sorted({str(w.message).split("\n")[0][:240] for w in caught if "determinis" in str(w.message).lower()})
    print(json.dumps(dict(warnings=msgs, fa3=fa.USE_FA3, fa3_deterministic=fa.fa3_supports_deterministic())))


def divergence(a, b):
    """Relative weight difference on the sampled coordinates, and the largest per-step loss difference."""
    wa, wb = torch.load(a["sample"]), torch.load(b["sample"])
    return dict(weights=((wa - wb).norm() / wb.norm()).item(),
                loss=max(abs(x - y) for x, y in zip(a["losses"], b["losses"])))


def run_determinism_part(args, sh, fast_steps=FAST_PATH_STEPS):
    """Each item is attempted on its own: a failed worker is recorded and the rest still run; the report is
    rewritten after every item, so a crash keeps what was already measured."""
    label = candidate_label
    depth = args.depth
    path = os.path.join(args.out_dir, f"report_determinism_d{depth}.json")
    rep = {"fast_steps": fast_steps, "det": {}, "fast": {}}
    save = lambda: dump(rep, path)
    rep["survey"] = attempt(lambda: run_worker("survey", config("reference", depth=depth), args.out_dir))
    save()
    # cost of determinism on the pinned code's step
    t = time_configs([config("reference", depth=depth), config("reference", depth=depth, deterministic=True)], args, reps=1, profile=False)
    rep["cost_ms"] = {k: (v if failed(v) else v["ms_per_step"]) for k, v in t.items()}
    save()
    # deterministic training: is the pinned code repeatable? If so, is each change bit-identical to it?
    det = lambda v, cache="off", kw={}: attempt(lambda: run_worker("train_hash", config(v, depth=depth, cache=cache, deterministic=True, **kw),
                                                                   args.out_dir, steps=3))
    loss_diff = lambda a, b: max(abs(x - y) for x, y in zip(a["losses"], b["losses"]))
    r1, r2 = det("reference"), det("reference")
    if failed(r1) or failed(r2):
        rep["det_repeatable"], rep["det_control_failed"] = None, (r1 if failed(r1) else r2)["failed"]
    else:
        rep["det_repeatable"], rep["det_control_loss_diff"] = r1["hash"] == r2["hash"], loss_diff(r1, r2)
    save()
    if rep["det_repeatable"]:
        for v, cache, kw in candidates():
            r = det(v, cache, kw)
            rep["det"][label(v, cache, kw)] = r if failed(r) else dict(identical=r["hash"] == r1["hash"], loss_diff=loss_diff(r, r1))
            save()
    # fast path: the real kernels, fast_steps steps; the pinned code three times is the control
    fast = lambda v, cache, lab, kw={}: attempt(lambda: run_worker("train_hash", config(v, depth=depth, cache=cache, **kw), args.out_dir,
                                                                   steps=fast_steps, label=f"{lab}_d{depth}"))
    refs = [r for r in (fast("reference", "off", f"reference_{i}") for i in range(3)) if not failed(r)]
    if len(refs) < 2:
        rep["fast_control"] = {"failed": f"only {len(refs)} of 3 control runs finished"}
    else:
        pairs = [divergence(refs[i], refs[j]) for i in range(len(refs)) for j in range(i)]
        ctrl = {k: max(pp[k] for pp in pairs) for k in ("weights", "loss")}
        rep["fast_control"] = dict(pairs=pairs, max=ctrl)
        save()
        for v, cache, kw in candidates():
            r = fast(v, cache, label(v, cache, kw), kw)
            if not failed(r):
                r = divergence(r, refs[0])
                r["passed"] = r["weights"] <= DIVERGENCE_FACTOR * ctrl["weights"] and r["loss"] <= DIVERGENCE_FACTOR * ctrl["loss"]
            rep["fast"][label(v, cache, kw)] = r
            save()
    save()

    print(f"\nDeterminism (plan A6), depth {depth}. A measuring tool: training never uses these settings.")
    sv = rep["survey"]
    if failed(sv):
        print(f"  Survey failed: {sv['failed']}")
    else:
        print(f"  FA3 loaded: {sv['fa3']}; FA3 deterministic backward available: {sv['fa3_deterministic']}")
        print(f"  Ops without a deterministic version ({len(sv['warnings'])}):" + "".join(f"\n    {w}" for w in sv["warnings"]))
    suffix = "" if depth == 16 else f"_d{depth}"
    normal, detms = rep["cost_ms"][f"reference{suffix}"], rep["cost_ms"][f"reference{suffix}_det"]
    if failed(normal) or failed(detms):
        print("  Cost: failed: " + "; ".join(x["failed"] for x in (normal, detms) if failed(x)))
    else:
        print(f"  Cost: pinned step {normal:.1f} ms normal, {detms:.1f} ms deterministic ({(detms / normal - 1):+.1%})")
    if rep["det_repeatable"] is None:
        print(f"  Deterministic training, 3 steps: control failed: {rep['det_control_failed']}")
    else:
        print(f"  Deterministic training, 3 steps: pinned code repeatable: {rep['det_repeatable']} (loss diff {rep['det_control_loss_diff']:.1e})")
    for n, r in rep["det"].items():
        print(f"    {n:<38} " + (f"failed: {r['failed']}" if failed(r) else
                                  f"bit-identical to the pinned code: {r['identical']} (loss diff {r['loss_diff']:.1e})"))
    if failed(rep["fast_control"]):
        print(f"  Fast path, {fast_steps} steps: control failed: {rep['fast_control']['failed']}")
    else:
        c = rep["fast_control"]["max"]
        print(f"  Fast path, {fast_steps} steps, normal kernels. Pinned code vs itself (largest of {len(rep['fast_control']['pairs'])} pairs): "
              f"weights {c['weights']:.2e}, loss {c['loss']:.2e}. PASS = at most {DIVERGENCE_FACTOR}x both:")
        for n, d in rep["fast"].items():
            if failed(d):
                print(f"    {n:<38} failed: {d['failed']}")
                continue
            print(f"    {n:<38} {'PASS' if d['passed'] else 'FAIL'}  weights {d['weights']:.2e} ({d['weights'] / max(c['weights'], 1e-30):.2f}x),"
                  f" loss {d['loss']:.2e} ({d['loss'] / max(c['loss'], 1e-30):.2f}x)")
    print("  Rule C2: a change qualifies if bit-identical under deterministic training, or if it passes the fast path.")
    for v, cache, kw in candidates():
        n = label(v, cache, kw)
        dr, fr = rep["det"].get(n, {}), rep["fast"].get(n, {})
        if dr.get("identical") or fr.get("passed"):
            verdict = "qualifies"
        elif (not dr or failed(dr)) and (not fr or failed(fr)):
            verdict = "not tested (failed or skipped)"
        else:
            verdict = "does not qualify"
        print(f"    {n:<38} {verdict}")


# -----------------------------------------------------------------------------
# Part "pin" (Step 4): the pinned speed code at one shape, and part "memory": what fills the GPU

def run_pin_part(args, sh):
    """Dense, port-exact, and port-exact with count sort and fused grad (the Step 4 pin), timed with the compiled weight
    cache at --depth, --device-batch-size and --tokens-per-step, with peak memory; and whether the pin is bit-identical
    to port-exact by deterministic training (port-exact twice is the control)."""
    d = args.depth
    cfg = lambda v, kw, **extra: config(v, depth=d, cache="compiled", **kw, **extra)
    tag = lambda v, kw: config_tag(cfg(v, kw))
    items = (("dense", {}), ("port-exact", {}), ("port-exact", PIN_KW)) + mem_budget_items(args)
    shape = tag("dense", {})[len("dense"):].lstrip("_").replace("_cache-compiled", "") or f"d{d}"
    path = os.path.join(args.out_dir, f"report_pin_{shape}.json")
    rep = {}
    save = lambda: dump(rep, path)
    st = time_configs([cfg(v, kw) for v, kw in items], args, save=lambda out: (rep.update(timing=step_summary(out)), save()))
    det = lambda v, kw: attempt(lambda: run_worker("train_hash", cfg(v, kw, deterministic=True), args.out_dir, steps=3))
    ctrl = [det("port-exact", {}), det("port-exact", {})]
    rep["control_repeatable"] = None if any(failed(r) for r in ctrl) else ctrl[0]["hash"] == ctrl[1]["hash"]
    r = det("port-exact", PIN_KW)
    rep["pin_identical"] = r if failed(r) or failed(ctrl[0]) else dict(
        identical=r["hash"] == ctrl[0]["hash"], loss_diff=max(abs(x - y) for x, y in zip(r["losses"], ctrl[0]["losses"])))
    save()
    dense, base = st[tag("dense", {})], st[tag("port-exact", {})]
    tokens = next((x["tokens_per_step"] for x in st.values() if not failed(x)), 0)
    print(f"\nStep 4 pin, depth {d}, {tokens:,} tokens per step, weight cache (compiled), {args.reps} processes each.")
    print(f"  {'version':<44}{'ms':>9}{'spread':>8}{'MoE/dense':>11}{'vs port-exact':>15}{'peak GiB':>10}")
    for v, kw in items:
        x, name = st[tag(v, kw)], tag(v, kw)
        if failed(x):
            print(f"  {name:<44}failed: {x['failed']}")
            continue
        ratio = "" if v == "dense" or failed(dense) else f"{x['ms_per_step'] / dense['ms_per_step']:.4f}x"
        vs = f"{x['ms_per_step'] - base['ms_per_step']:+.1f}" if kw and not failed(base) else ""
        print(f"  {name:<44}{x['ms_per_step']:>9.1f}{x['spread']:>8.1f}{ratio:>11}{vs:>15}{str(x['peak_allocated_gib']):>10}")
    pi = rep["pin_identical"]
    print(f"  Deterministic control (port-exact twice) repeatable: {rep['control_repeatable']}")
    print("  Pin bit-identical to port-exact: " + (f"failed: {pi['failed']}" if failed(pi) else f"{pi['identical']} (loss diff {pi['loss_diff']:.2e})"))


def mem_budget_items(args):
    """The pin again at each --mem-budgets value (the compiler's activation_memory_budget); with --recompute-act, also
    the pin with the experts' relu^2 recomputed, alone and at each budget."""
    budgets = [float(b) for b in (getattr(args, "mem_budgets", None) or "").split(",") if b]
    ract = [dict(recompute_act=True)] if getattr(args, "recompute_act", False) else []
    return tuple(("port-exact", dict(PIN_KW, **kw)) for kw in [dict(mem_budget=b) for b in budgets] + ract
                 + [dict(recompute_act=True, mem_budget=b) for r in ract for b in budgets])


MEMORY_STEPS = 2 # the second step is the first with the optimizer's state in memory


def live_blocks(snap):
    """Allocated blocks of a CUDA memory snapshot, grouped by the first nanochat or compiled-code frame of their
    allocation (blocks allocated before recording started have no frames) and by size."""
    by_site, by_size, total = {}, {}, 0
    for seg in snap["segments"]:
        for b in seg["blocks"]:
            if b["state"] != "active_allocated":
                continue
            size = b.get("requested_size") or b["size"]
            frames = b.get("frames") or []
            site = next((f"{os.path.basename(f['filename'])}:{f['line']} {f['name']}" for f in frames
                         if "nanochat" in f["filename"] or "torchinductor" in f["filename"] or "/scripts/" in f["filename"]),
                        "before recording" if not frames else "other")
            for k, dd in ((site, by_site), (size, by_size)):
                n, t = dd.get(k, (0, 0))
                dd[k] = (n + 1, t + size)
            total += size
    top = lambda dd: [dict(key=k, count=n, gib=round(t / 2**30, 3)) for k, (n, t) in sorted(dd.items(), key=lambda kv: -kv[1][1])[:25]]
    return dict(live_gib=round(total / 2**30, 3), by_site=top(by_site), by_size=top(by_size))


def worker_memory(c, out_dir, steps=MEMORY_STEPS):
    """Train `steps` steps with the allocator's history recorded. On an out-of-memory error, an observer takes the
    snapshot before anything is freed, so the report shows what was live when memory ran out; otherwise it shows what
    is live after the last step, with the peak. The full snapshot is kept for torch.cuda.memory's viewer."""
    _, train_step = build_training(c)
    snaps = []
    torch._C._cuda_attach_out_of_memory_observer(lambda *a: snaps.append(torch.cuda.memory._snapshot()))
    torch.cuda.memory._record_memory_history(max_entries=200_000, stacks="python")
    oom = None
    try:
        for s in range(steps):
            train_step(s)
    except torch.OutOfMemoryError as e:
        oom = next((l for l in str(e).splitlines() if l.strip()), "")[:400]
    snap = snaps[0] if snaps else torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)
    gib = lambda f: round(f() / 2**30, 2)
    res = dict(config=c, oom=oom, peak_allocated_gib=gib(torch.cuda.max_memory_allocated),
               total_gib=gib(lambda: torch.cuda.get_device_properties(0).total_memory), **live_blocks(snap))
    name = f"memory_{config_tag(c)}"
    with gzip.open(os.path.join(out_dir, name + ".pickle.gz"), "wb") as f:
        pickle.dump(snap, f)
    dump(res, os.path.join(out_dir, name + ".json"))


def run_memory_part(args, sh):
    """Dense and the pin at --depth, --device-batch-size and --tokens-per-step: does it fit, and what is live at the
    peak or when memory runs out. A worker that runs out of memory still writes its report."""
    cfgs = [config(v, depth=args.depth, cache="compiled", **kw) for v, kw in (("dense", {}), ("port-exact", PIN_KW)) + mem_budget_items(args)]
    print(f"\nMemory, depth {args.depth} ({MEMORY_STEPS} steps each, allocator history recorded):")
    for c in cfgs:
        r = attempt(lambda: run_worker("memory", c, args.out_dir))
        path = os.path.join(args.out_dir, f"memory_{config_tag(c)}.json")
        if not os.path.exists(path):
            print(f"  {config_tag(c)}: no report ({r.get('failed') if failed(r) else 'unknown'})")
            continue
        with open(path) as f:
            m = json.load(f)
        print(f"  {config_tag(c)}: " + (f"OUT OF MEMORY: {m['oom']}" if m["oom"] else "fits")
              + f"; peak allocated {m['peak_allocated_gib']} GiB of {m['total_gib']}; live at the snapshot {m['live_gib']} GiB")
        for k in ("by_site", "by_size"):
            print(f"    largest live groups {k.replace('_', ' ')}:")
            for g in m[k][:12]:
                print(f"      {g['gib']:>8.3f} GiB  {g['count']:>5}x  {g['key']}")

# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Speed checks for the MoE dispatch rewrite and the weight cache")
    p.add_argument("--part", choices=["dispatch", "weight-cache", "rounding", "determinism", "steps", "fp8-layers", "fp8-experts",
                                      "stack-steps", "partb", "mstack", "pin", "memory"], default="dispatch")
    p.add_argument("--device-batch-size", type=int, default=None, help="override the depth's default (e.g. after an out-of-memory error); shows in file names")
    p.add_argument("--tokens-per-step", type=int, default=None, help="tokens per optimizer step (sets the micro-steps); shows in file names")
    p.add_argument("--kv-heads", type=int, default=None, help="GQA: key/value heads (default: one per head, as base_train); shows in file names")
    p.add_argument("--short", action="store_true", help="stack-steps: dense and stack only (BF16)")
    p.add_argument("--recompute-act", action="store_true", help="pin, memory: also run the pin with the experts' relu^2 recomputed in backward (--moe-recompute-act), alone and at each --mem-budgets value")
    p.add_argument("--mem-budgets", type=str, default=None, help="pin, memory: also run the pin at each of these activation memory budgets, e.g. 0.9,0.8")
    p.add_argument("--candidates", type=str, default=None, help="determinism: comma list of labels to test, e.g. stack_cache-compiled")
    p.add_argument("--smoke", action="store_true", help="tiny shapes on CPU: verify and layer timing only")
    p.add_argument("--out-dir", type=str, default="run_records/moe_speed")
    p.add_argument("--reps", type=int, default=2, help="timing processes per configuration")
    p.add_argument("--depth", type=int, default=16, choices=sorted(DEPTH_DEFAULTS), help="model depth for the parts that take it")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--worker", choices=["step", "train_hash", "survey", "memory"], help="internal")
    p.add_argument("--config", type=str, help="internal: JSON from config()")
    p.add_argument("--steps", type=int, default=3, help="internal")
    p.add_argument("--label", type=str, help="internal")
    args = p.parse_args()
    if args.worker and os.environ.get(FAIL_TAG_ENV) and os.environ[FAIL_TAG_ENV] == config_tag(json.loads(args.config)):
        raise RuntimeError(f"forced failure for {os.environ[FAIL_TAG_ENV]} (test hook {FAIL_TAG_ENV})")
    if args.worker == "train_hash":
        return worker_train_hash(json.loads(args.config), args.steps, args.out_dir, args.label)
    if args.worker == "survey":
        return worker_survey(json.loads(args.config))
    if args.worker == "step":
        return worker_step(json.loads(args.config), args.out_dir, not args.no_profile)
    if args.worker == "memory":
        return worker_memory(json.loads(args.config), args.out_dir)

    os.makedirs(args.out_dir, exist_ok=True)
    OVERRIDES.update(device_batch_size=args.device_batch_size, tokens_per_step=args.tokens_per_step, kv_heads=args.kv_heads)
    if args.candidates:
        global DETERMINISM_CANDIDATES
        DETERMINISM_CANDIDATES = select_candidates(args.candidates)
    torch._dynamo.config.capture_scalar_outputs = True # as base_train
    sh = shapes(args.smoke, args.depth)
    if not args.smoke and not torch.cuda.is_available():
        sys.exit("Needs a GPU. Use --smoke to test on CPU.")
    if args.part == "weight-cache":
        return run_weight_cache_part(args, sh)
    if args.part == "rounding":
        return run_rounding_part(args, sh)
    if args.part == "determinism":
        return run_determinism_part(args, sh)
    if args.part == "steps":
        return run_steps_part(args, sh)
    if args.part == "fp8-layers":
        return run_fp8_layers_part(args, sh)
    if args.part == "fp8-experts":
        return run_fp8_experts_part(args, sh)
    if args.part == "stack-steps":
        return run_stack_steps_part(args, sh)
    if args.part == "partb":
        return run_partb_part(args, sh)
    if args.part == "mstack":
        return run_mstack_part(args, sh)
    if args.part == "pin":
        return run_pin_part(args, sh)
    if args.part == "memory":
        return run_memory_part(args, sh)
    report = {"verify": verify(sh)}
    if not args.smoke:
        report["verify"].update(verify_training())
    report["layer_ms"] = time_layer(sh, iters=5 if args.smoke else 50)
    if not args.smoke:
        report["step"] = time_configs([config(v) for v in ("dense",) + VARIANTS], args)
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    vr = report["verify"]
    print("\nVerification (strict check: is exact bit-identical to reference?):")
    for k in ("eager", "compiled"):
        print(f"  layer {k:<8} exact identical: {vr[f'layer_{k}_exact_identical']} (max diff {vr[f'layer_{k}_exact_maxdiff']:.1e}); "
              f"fused identical: {vr[f'layer_{k}_fused_identical']} (max diff {vr[f'layer_{k}_fused_maxdiff']:.1e})")
    if "train_weights_identical" in vr:
        print(f"  3 compiled training steps, same data. Control (reference twice) identical: {vr['train_control_identical']} "
              f"(loss diff {vr['train_loss_diff_control']:.1e}). Exact vs reference identical: {vr['train_weights_identical']} "
              f"(loss diff {vr['train_loss_diff_exact']:.1e}).")
        if not vr["train_control_identical"]:
            print("  The control differs, so GPU training is not bit-reproducible here; rely on the layer checks, and on the\n"
                  "  exact-vs-reference loss difference being no larger than the control's.")
    lm = report["layer_ms"]
    print("\nOne MoE layer, compiled forward + backward, ms:")
    for v in VARIANTS:
        print(f"  {v:<10}{lm[v]:>9.3f}   ({lm[v] - lm['reference']:+.3f} vs reference)")
    if "step" in report:
        st = report["step"]
        dense = st["dense"]["ms_per_step"]
        print("\nFull training step, median ms (slowdown vs dense):")
        for v in ("dense",) + VARIANTS:
            ms = st[v]["ms_per_step"]
            print(f"  {v:<10}{ms:>9.1f}   {ms / dense:.4f}x")
        print("\nGPU kernel ms per step by component (forward + backward + optimizer):")
        comps = sorted({c for v in VARIANTS for row in st[v]["kernel_ms_per_step"].values() for c in row})
        print(f"  {'component':<24}" + "".join(f"{v:>11}" for v in VARIANTS))
        for c in comps:
            vals = [sum(row.get(c, 0.0) for row in st[v]["kernel_ms_per_step"].values()) for v in VARIANTS]
            print(f"  {c:<24}" + "".join(f"{x:>11.1f}" for x in vals))
    training_broken = vr.get("train_control_identical") and not vr.get("train_weights_identical")
    if not all(vr[f"layer_{k}_exact_identical"] for k in ("eager", "compiled")) or training_broken:
        print("\nNOTE: exact is not bit-identical to reference here. The study's rule (Section 9) allows normal rounding:\n"
              "run --part=rounding to judge, and don't adopt it until that passes.")


if __name__ == "__main__":
    main()
