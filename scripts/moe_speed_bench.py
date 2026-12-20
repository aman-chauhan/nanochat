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
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True") # same as base_train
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

from nanochat.moe import MoE, Permute

VARIANTS = ("reference", "exact", "fused")
TOTAL_BATCH_SIZE = 524288
WARMUP_STEPS = 11
TIMED_STEPS = 30
PROFILED_STEPS = 2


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


FORWARDS = {"reference": reference_forward, "exact": MoE.forward, "fused": fused_forward}


def use(variant):
    MoE.forward = FORWARDS[variant]


# -----------------------------------------------------------------------------
# Shapes

def shapes(smoke):
    if smoke:
        return dict(device="cpu", n_layer=2, n_embd=128, n_head=2, B=2, S=64, vocab=None, dtype=torch.float32)
    return dict(device="cuda", n_layer=16, n_embd=1024, n_head=8, B=32, S=2048, vocab=None, dtype=torch.bfloat16)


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
    runs = []
    for v in ("reference", "reference", "exact"):
        r = subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--worker=train_hash", f"--variant={v}",
                            f"--steps={steps}"], check=True, capture_output=True, text=True)
        runs.append(json.loads(r.stdout.strip().splitlines()[-1]))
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
        r = subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--worker=train_hash", f"--variant={variant}",
                            f"--steps={steps}", f"--cache-weights={cache}"] + (["--fp8"] if fp8 else []),
                           check=True, capture_output=True, text=True)
        return json.loads(r.stdout.strip().splitlines()[-1])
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
        report["step"] = {}
        for variant, fp8 in CACHE_CONFIGS:
            for c in modes(fp8):
                t = tag(variant, fp8, c)
                subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--worker=step", f"--variant={variant}",
                                f"--device-batch-size={args.device_batch_size}", f"--out-dir={args.out_dir}", f"--cache-weights={c}"]
                               + (["--fp8"] if fp8 else []) + (["--no-profile"] if args.no_profile else []), check=True)
                with open(os.path.join(args.out_dir, f"step_{t}.json")) as f:
                    report["step"][t] = json.load(f)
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


def rounding_case(build, x, g, variants, backend="inductor"):
    """variants: {name: setup(module) -> None}, the first being the current code. Returns envelope, control, changes."""
    def run(setup, compiled):
        torch._dynamo.reset()
        m = build()
        setup(m)
        return strip(layer_run(torch.compile(m, dynamic=False, backend=backend) if compiled else m, x, g))
    names = list(variants)
    cur = variants[names[0]]
    cur_eager, cur_comp, cur_comp2 = run(cur, False), run(cur, True), run(cur, True)
    res = dict(envelope=tensor_diffs(cur_comp, cur_eager), control=tensor_diffs(cur_comp2, cur_comp),
               control_identical=compare(cur_comp2, cur_comp)[0], changes={})
    for n in names[1:]:
        d = tensor_diffs(run(variants[n], True), cur_comp)
        passed, per = judge(d, res["envelope"])
        res["changes"][n] = dict(diffs=d, passed=passed, per_tensor=per)
    return res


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
                                       {v: (lambda m, v=v: use(v)) for v in VARIANTS})
    use("exact")
    # Weight cache
    def linear_fp8():
        torch.manual_seed(0)
        return Float8Linear.from_float(torch.nn.Linear(sh["n_embd"], 4 * sh["n_embd"], bias=False, device=sh["device"]))
    cache_variants = {"off": lambda m: None,
                      "eager_refresh": lambda m: weight_cache.enable(m),
                      "compiled_refresh": lambda m: weight_cache.enable(m, compile_refresh=True)}
    for name, build, out_dim in (("moe_bf16", lambda: make_layer(sh), sh["n_embd"]),
                                 ("moe_fp8_shared", lambda: fp8_convert(make_layer(sh)), sh["n_embd"]),
                                 ("linear_fp8", linear_fp8, 4 * sh["n_embd"])):
        gg = torch.randn(sh["B"], sh["S"], out_dim, device=sh["device"]).to(COMPUTE_DTYPE)
        # CPU inductor crashes on some FP8 graphs ("stack smashing detected"), cache on or off; the GPU uses inductor
        backend = "aot_eager" if sh["device"] == "cpu" and "fp8" in name else "inductor"
        report[f"cache_{name}"] = rounding_case(build, x, gg, cache_variants, backend)
    report["fp8_scales"] = fp8_scale_check(sh, [fp8_convert(make_layer(sh)), linear_fp8()])
    with open(os.path.join(args.out_dir, "report_rounding.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nRounding check. PASS = every tensor within {ROUNDING_FACTOR}x the current code's own compiled-vs-eager difference"
          f"\n(the envelope) or the floors: relative {REL_FLOOR:.1e} in norm, and {ABS_FLOOR:.1e} of the tensor's magnitude per element."
          "\nRelative differences are norm(diff) / norm(current). bf16 steps are diagnostic only (inflated where values cancel).")
    for case, r in report.items():
        if case == "fp8_scales":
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
    f8 = report["fp8_scales"]
    print(f"\nFP8 quantization, eager vs compiled, {f8['weights']} weights: scale differs for {f8['scale_mismatch']}, "
          f"bytes differ for {f8['byte_mismatch']} (at most {f8['max_share_bytes_differing']:.2%} of a weight's bytes)")


# -----------------------------------------------------------------------------
# 3 and 4. full training steps, in a worker process per variant

def fp8_convert(model):
    """Convert Linear layers to Float8Linear with base_train's --fp8 filter."""
    import torch.nn as nn
    from nanochat.fp8 import convert_to_float8_training
    def keep(mod, fqn):
        return (isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0
                and min(mod.in_features, mod.out_features) >= 128)
    convert_to_float8_training(model, module_filter_fn=keep)
    return model


def tag(variant, fp8=False, cache="off"):
    return variant + ("_fp8" if fp8 else "") + ("" if cache == "off" else f"_cache-{cache}")


def build_training(variant, device_batch_size, fp8=False, cache="off"):
    from nanochat.common import compute_init
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer
    *_, device = compute_init("cuda", seed=42)
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.recompile_limit = 16
    tokenizer = get_tokenizer()
    moe = {} if variant == "dense" else dict(num_experts=8, top_k=1)
    if variant != "dense":
        use(variant)
    config = GPTConfig(sequence_len=2048, vocab_size=tokenizer.get_vocab_size(), n_layer=16, n_head=8, n_kv_head=8, n_embd=1024, **moe)
    with torch.device("meta"):
        orig_model = GPT(config)
    orig_model.to_empty(device=device)
    orig_model.init_weights()
    if fp8:
        fp8_convert(orig_model)
    if cache != "off": # same order as base_train: after FP8 conversion, before compile
        from nanochat import weight_cache
        weight_cache.enable(orig_model, compile_refresh=cache == "compiled")
    model = torch.compile(orig_model, dynamic=False)
    optimizer = orig_model.setup_optimizer(unembedding_lr=0.008, embedding_lr=0.3, weight_decay=0.28) # base_train defaults
    if cache != "off":
        weight_cache.refresh_after_each_step(optimizer, orig_model)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, device_batch_size, 2048, split="train", device=device)
    accum = TOTAL_BATCH_SIZE // (device_batch_size * 2048)
    state = {"batch": next(loader)}

    def train_step(step, split=False):
        from torch.profiler import record_function
        sync = torch.cuda.synchronize if split else (lambda: None)
        torch.cuda.synchronize()
        t0 = time.time()
        loss_total = torch.zeros((), device=device)
        for _ in range(accum):
            x, y, _ = state["batch"]
            with record_function("phase:forward"):
                loss = model(x, y)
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
        torch.cuda.synchronize()
        return (time.time() - t0) * 1000, loss_total / accum # .item() later, outside the timed region

    return orig_model, train_step


def worker_train_hash(variant, steps, fp8=False, cache="off"):
    orig_model, train_step = build_training(variant, 32, fp8, cache)
    losses = [train_step(s)[1].item() for s in range(steps)]
    h = hashlib.sha256()
    for k, v in sorted(orig_model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().float().cpu().numpy().tobytes())
    print(json.dumps(dict(losses=losses, hash=h.hexdigest())))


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


def worker_step(variant, device_batch_size, out_dir, profile_steps, fp8=False, cache="off"):
    from torch.profiler import ProfilerActivity, profile
    from nanochat.flash_attention import USE_FA3
    import scripts.step0_profile as sp
    if not USE_FA3:
        sys.exit("Flash Attention 3 did not load, so timings would not describe the real training step.")
    _, train_step = build_training(variant, device_batch_size, fp8, cache)
    ms = [train_step(s)[0] for s in range(WARMUP_STEPS + TIMED_STEPS)][WARMUP_STEPS:]
    result = dict(ms_per_step=statistics.median(ms), ms_min=min(ms), ms_max=max(ms))
    if profile_steps:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for i in range(PROFILED_STEPS):
                train_step(WARMUP_STEPS + TIMED_STEPS + i, split=True)
        path = os.path.join(out_dir, f"trace_{tag(variant, fp8, cache)}.json.gz")
        prof.export_chrome_trace(path)
        with gzip.open(path, "rt") as f:
            events = json.load(f)["traceEvents"]
        sp.classify = classify_with_casts # same summary, with dtype conversions counted separately
        table, top = sp.summarize(events, PROFILED_STEPS)
        result["kernel_ms_per_step"] = table
        result["top_kernels"] = top
    with open(os.path.join(out_dir, f"step_{tag(variant, fp8, cache)}.json"), "w") as f:
        json.dump(result, f, indent=2)


# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Speed checks for the MoE dispatch rewrite and the weight cache")
    p.add_argument("--part", choices=["dispatch", "weight-cache", "rounding"], default="dispatch")
    p.add_argument("--smoke", action="store_true", help="tiny shapes on CPU: verify and layer timing only")
    p.add_argument("--device-batch-size", type=int, default=32)
    p.add_argument("--out-dir", type=str, default="run_records/moe_speed")
    p.add_argument("--worker", choices=["step", "train_hash"], help="internal")
    p.add_argument("--variant", choices=("dense",) + VARIANTS, help="internal")
    p.add_argument("--steps", type=int, default=3, help="internal")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--fp8", action="store_true", help="internal")
    p.add_argument("--cache-weights", choices=CACHE_MODES, default="off", help="internal")
    args = p.parse_args()
    if args.worker == "train_hash":
        return worker_train_hash(args.variant, args.steps, args.fp8, args.cache_weights)
    if args.worker == "step":
        return worker_step(args.variant, args.device_batch_size, args.out_dir, not args.no_profile and args.variant != "dense",
                           args.fp8, args.cache_weights)

    os.makedirs(args.out_dir, exist_ok=True)
    torch._dynamo.config.capture_scalar_outputs = True # as base_train
    sh = shapes(args.smoke)
    if not args.smoke and not torch.cuda.is_available():
        sys.exit("Needs a GPU. Use --smoke to test on CPU.")
    if args.part == "weight-cache":
        return run_weight_cache_part(args, sh)
    if args.part == "rounding":
        return run_rounding_part(args, sh)
    report = {"verify": verify(sh)}
    if not args.smoke:
        report["verify"].update(verify_training())
    report["layer_ms"] = time_layer(sh, iters=5 if args.smoke else 50)
    if not args.smoke:
        report["step"] = {}
        for v in ("dense",) + VARIANTS:
            subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--worker=step", f"--variant={v}",
                            f"--device-batch-size={args.device_batch_size}", f"--out-dir={args.out_dir}"]
                           + (["--no-profile"] if args.no_profile else []), check=True)
            with open(os.path.join(args.out_dir, f"step_{v}.json")) as f:
                report["step"][v] = json.load(f)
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
