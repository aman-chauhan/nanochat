"""
Once-per-step weight conversions. Opt-in: base_train --cache-weights=compiled (or eager, BF16 only).

Master weights are fp32 and change only in optimizer.step(), but a training step runs
grad_accum_steps forward/backward passes, and every pass converts every weight again:
  - Linear (attention, dense MLP, shared expert, router, lm_head): fp32 -> bf16
  - ExpertGroup (routed experts): fp32 -> bf16 for torch._grouped_mm
  - Float8Linear: max |w| for the scale, fp32 -> fp8, and in backward a transposed
    fp8 copy (cuBLAS FP8 wants the weight column-major for grad_input)
With the cache on, these conversions run once after each optimizer step (and once in
enable()) into non-persistent buffers, and every micro-step, evaluation and sample reads
them. Activations still convert every micro-step: they change every micro-step.

Exact. Each cached tensor comes from the same conversion applied to the same weights,
and each cached op's backward returns what the uncached op's backward returns: a cast's
gradient is the incoming gradient cast back to fp32, and the FP8 weight gradient never
used the quantized weight. So training is bit-identical with the cache on or off, provided
the refresh runs the way the model runs (next paragraph). tests/test_weight_cache.py checks this
on CPU; scripts/moe_speed_bench.py --part=weight-cache and --part=rounding check it on the GPU.

Refresh the way the model runs. torch.compile can compute an FP8 scale one bit differently
from eager code: on an H100, 10 of 67 test weights, with identical quantized bytes. The scale
feeds the FP8 matmul, so an eager refresh under a compiled model shifts a few outputs slightly
(within normal rounding per --part=rounding, but not bit-identical), and so would a compiled
refresh under an eager model. base_train compiles the model, so it refuses --cache-weights=eager
with --fp8. BF16 casts round the same either way, so eager refresh is exact for them.

Not saved. The buffers are non-persistent, so checkpoints are unchanged, and enable()
rebuilds the cache from whatever weights the model holds.

Stale is the failure mode: a weight changed in place without refresh() afterwards makes
every forward silently use the old weight. enable() refreshes after every optimizer.step()
through a post-step hook; check_fresh() compares every cached tensor with a fresh
conversion, and base_train runs it at each evaluation.
"""
import torch
import torch.nn as nn

SUFFIX = "_cached"
MAIN_GRAD = "_main_grad"


class CachedCast(torch.autograd.Function):
    """weight.to(cached.dtype), with the value read from the cache. The backward is a
    cast's backward: the incoming gradient cast back to the weight's dtype."""

    @staticmethod
    def forward(ctx, weight, cached):
        ctx.weight_dtype = weight.dtype
        return cached

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.weight_dtype), None


class CachedCastAccum(torch.autograd.Function):
    """CachedCast whose backward adds the incoming gradient straight into the weight's fp32 main-grad buffer, one
    kernel (read 2 + 4 bytes, write 4), instead of returning an fp32 copy that autograd then adds into .grad (cast:
    read 2, write 4; add: read 8, write 4). Bit-identical: bf16 -> fp32 is exact, and the buffer starts each step at
    -0.0, the additive identity, so it holds the same fp32 sum in the same order. The optimizer reads it as p.grad
    (attach_main_grads). Opt-in, routed experts only: enable(model, fused_grad=True)."""
    @staticmethod
    def forward(ctx, weight, cached, main_grad):
        # A plain attribute, not save_for_backward: the buffer is where the gradient goes, not an input to it, and
        # with --muon-stacked the buffers are views of one tensor, whose shared version counter would make every
        # other layer's add look like a forbidden in-place change of this saved tensor.
        ctx.main_grad = main_grad
        return cached

    @staticmethod
    def backward(ctx, grad):
        ctx.main_grad.add_(grad)
        return None, None, None


def cast(module, name, dtype):
    """getattr(module, name).to(dtype), served from the cache when the cache holds that dtype.
    With no cache (the default) this is exactly the uncached cast."""
    weight = getattr(module, name)
    cached = getattr(module, name + SUFFIX, None)
    if cached is not None and cached.dtype == dtype:
        main_grad = getattr(module, name + MAIN_GRAD, None)
        if main_grad is not None and weight.requires_grad and torch.is_grad_enabled():
            return CachedCastAccum.apply(weight, cached, main_grad)
        return CachedCast.apply(weight, cached)
    return weight.to(dtype=dtype)


def _entries(model):
    """(module, kind, name, dtype) for everything this model can cache.
    kind "cast": one buffer, name + SUFFIX. kind "fp8": three buffers, see Float8Linear.forward. kind "rows":
    four buffers for FP8 experts (nanochat/fp8_experts.py), the weight quantized per row in both orientations."""
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.fp8 import Float8Linear
    out = []
    for module in model.modules():
        if isinstance(module, Float8Linear):
            out.append((module, "fp8", "weight", torch.float8_e4m3fn))
            continue
        if getattr(module, "fp8_rows", False): # FP8 experts: no bf16 copy needed, the weight gradient uses activations
            out += [(module, "rows", name, torch.float8_e4m3fn) for name in ("w_up", "w_down")]
            continue
        for name in getattr(module, "CACHED_WEIGHTS", ()):
            weight = getattr(module, name)
            # routed experts: grouped_mm runs in bf16 on CUDA; elsewhere every matmul runs in COMPUTE_DTYPE
            dtype = torch.bfloat16 if getattr(module, "CAST_TO_BF16_ON_CUDA", False) and weight.is_cuda else COMPUTE_DTYPE
            if dtype != weight.dtype: # a cast to its own dtype is free, nothing to cache
                out.append((module, "cast", name, dtype))
    return out


@torch.no_grad()
def _refresh(cast_src, cast_dst, fp8_src, fp8_dst, fp8_inv_dst, fp8_t_dst, rows_src, rows_q, rows_s, rows_tq, rows_ts):
    from nanochat.fp8 import _to_fp8
    from nanochat.fp8_experts import quant_rows
    for src, q, sc, tq, ts in zip(rows_src, rows_q, rows_s, rows_tq, rows_ts):
        a, b = quant_rows(src)                   # (E, N, K) per row over K: the forward operand
        q.copy_(a); sc.copy_(b)
        a, b = quant_rows(src.transpose(-2, -1)) # (E, K, N) per row over N: the input-gradient operand
        tq.copy_(a); ts.copy_(b)
    for src, dst in zip(cast_src, cast_dst):
        dst.copy_(src) # copy_ converts with the same rounding as .to()
    for src, dst, inv_dst, t_dst in zip(fp8_src, fp8_dst, fp8_inv_dst, fp8_t_dst):
        w_fp8, w_inv = _to_fp8(src, torch.float8_e4m3fn) # the exact call _Float8Matmul makes
        dst.copy_(w_fp8)
        inv_dst.copy_(w_inv)
        t_dst.copy_(w_fp8.t()) # t_dst.t() is _to_col_major(w_fp8): same values, same strides


def enable(model, compile_refresh=False, fused_grad=False):
    """Allocate the cache buffers on `model` (the uncompiled module) and fill them.
    Call after FP8 conversion and before the first forward. Returns (tensors cached, bytes)."""
    if hasattr(model, "_weight_cache"):
        raise RuntimeError("weight cache already enabled on this model")
    lists = dict(cast_src=[], cast_dst=[], fp8_src=[], fp8_dst=[], fp8_inv_dst=[], fp8_t_dst=[],
                 rows_src=[], rows_q=[], rows_s=[], rows_tq=[], rows_ts=[])
    nbytes = 0
    for module, kind, name, dtype in _entries(model):
        weight = getattr(module, name)
        if kind == "cast":
            buf = torch.empty_like(weight, dtype=dtype, memory_format=torch.contiguous_format)
            module.register_buffer(name + SUFFIX, buf, persistent=False)
            lists["cast_src"].append(weight); lists["cast_dst"].append(buf)
            if fused_grad and getattr(module, "CAST_TO_BF16_ON_CUDA", False): # the routed experts
                module.register_buffer(name + MAIN_GRAD, torch.full_like(weight, -0.0), persistent=False)
                weight._main_grad = getattr(module, name + MAIN_GRAD) # for readers of the gradient before the step (moe_diag)
                # (weight, module, buffer name): the buffer is looked up each time, as --muon-stacked re-homes it
                model._main_grads = getattr(model, "_main_grads", []) + [(weight, module, name + MAIN_GRAD)]
            nbytes += buf.numel() * buf.element_size()
        elif kind == "rows":
            e, n, k = weight.shape
            dev = weight.device
            bufs = dict(_fp8r=torch.empty(e, n, k, dtype=dtype, device=dev), _fp8r_s=torch.empty(e, n, device=dev),
                        _fp8rt=torch.empty(e, k, n, dtype=dtype, device=dev), _fp8rt_s=torch.empty(e, k, device=dev))
            for suffix, buf in bufs.items():
                module.register_buffer(name + suffix + SUFFIX, buf, persistent=False)
            lists["rows_src"].append(weight)
            for key, suffix in (("rows_q", "_fp8r"), ("rows_s", "_fp8r_s"), ("rows_tq", "_fp8rt"), ("rows_ts", "_fp8rt_s")):
                lists[key].append(bufs[suffix])
            nbytes += 2 * e * n * k + 4 * e * (n + k)
        else:
            n, k = weight.shape
            bufs = (torch.empty(n, k, dtype=dtype, device=weight.device),           # fp8 weight, row-major
                    torch.empty((), dtype=torch.float32, device=weight.device),     # inverse scale
                    torch.empty(k, n, dtype=dtype, device=weight.device))           # transposed fp8 copy
            for suffix, buf in zip(("_fp8", "_fp8_inv", "_fp8_t"), bufs):
                module.register_buffer(name + suffix + SUFFIX, buf, persistent=False)
            lists["fp8_src"].append(weight)
            for key, buf in zip(("fp8_dst", "fp8_inv_dst", "fp8_t_dst"), bufs):
                lists[key].append(buf)
            nbytes += 2 * n * k
    fn = torch.compile(_refresh, dynamic=False) if compile_refresh else _refresh
    model._weight_cache = (fn, lists)
    refresh(model)
    return len(lists["cast_dst"]) + len(lists["fp8_dst"]) + len(lists["rows_q"]), nbytes


def refresh(model):
    """Rebuild every cached tensor from the current weights."""
    fn, lists = model._weight_cache
    fn(**lists)


def refresh_after_each_step(optimizer, model):
    """Refresh the cache after every optimizer.step(). Returns the hook handle. With fused_grad, the main-grad
    buffers also become the weights' .grad before each step and are reset to -0.0 after it."""
    if getattr(model, "_main_grads", None):
        optimizer.register_step_pre_hook(lambda opt, args, kwargs: attach_main_grads(model))
        optimizer.register_step_post_hook(lambda opt, args, kwargs: reset_main_grads(model))
    return optimizer.register_step_post_hook(lambda opt, args, kwargs: refresh(model))


def attach_main_grads(model):
    for weight, module, name in model._main_grads:
        assert weight.grad is None, "fused_grad: autograd also produced a gradient for a fused weight"
        weight.grad = getattr(module, name)


@torch.no_grad()
def reset_main_grads(model):
    for weight, module, name in model._main_grads:
        getattr(module, name).fill_(-0.0)
        weight.grad = None # zero_grad(set_to_none=True) would too; the buffer itself is kept


@torch.no_grad()
def check_fresh(model):
    """Names of cached tensors that differ from a fresh conversion of their weight (empty = all fresh).
    A weight holding NaN also shows up here, since NaN never compares equal."""
    from nanochat.fp8 import _to_fp8
    fn, lists = model._weight_cache
    names = {id(t): n for n, t in model.named_buffers()}
    stale = [names[id(dst)] for src, dst in zip(lists["cast_src"], lists["cast_dst"]) if not torch.equal(src.to(dst.dtype), dst)]
    for src, dst, inv_dst, t_dst in zip(lists["fp8_src"], lists["fp8_dst"], lists["fp8_inv_dst"], lists["fp8_t_dst"]):
        w_fp8, w_inv = _to_fp8(src, torch.float8_e4m3fn)
        # compare fp8 tensors as bytes: torch.equal has no fp8 kernel on every backend
        if not (torch.equal(w_fp8.view(torch.uint8), dst.view(torch.uint8)) and torch.equal(w_inv, inv_dst)
                and torch.equal(w_fp8.t().contiguous().view(torch.uint8), t_dst.view(torch.uint8))):
            stale.append(names[id(dst)])
    from nanochat.fp8_experts import quant_rows
    for src, q, sc, tq, ts in zip(lists["rows_src"], lists["rows_q"], lists["rows_s"], lists["rows_tq"], lists["rows_ts"]):
        a, b = quant_rows(src)
        at, bt = quant_rows(src.transpose(-2, -1))
        if not (torch.equal(a.view(torch.uint8), q.view(torch.uint8)) and torch.equal(b, sc)
                and torch.equal(at.view(torch.uint8), tq.view(torch.uint8)) and torch.equal(bt, ts)):
            stale.append(names[id(q)])
    return stale
