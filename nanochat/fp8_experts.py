"""
Routed experts through FP8 grouped matmuls. Prototype for scripts/moe_speed_bench.py (plan A4 in
dev/MOE_SPEED_PLAN.md); not used by base_train.

Forward and the input gradient run torch._scaled_grouped_mm in e4m3 with one scale per row: per token for
activations and gradients, per output row for weights. The weight gradient stays BF16 (torch._grouped_mm),
as in upstream's removed FP8-experts version. Expert weights are quantized once per optimizer step by
nanochat/weight_cache.py, in both orientations (the forward uses W, the input gradient W^T, each with its
own per-row scales), so only activations and gradients are quantized per micro-step.

CPU has no _scaled_grouped_mm: there the matmuls are emulated by dequantizing, which tests the plumbing and
the scale layout but not the kernel's numerics or speed.
"""
import types

import torch
import torch.nn.functional as F

E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
ALIGN = None # rows per expert block; 16 if this GPU's _scaled_grouped_mm needs aligned groups


def quant_rows(x):
    """e4m3 with one scale per row of the last dimension. Returns (fp8 values, dequantization factor per row)."""
    amax = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12)
    scale = E4M3_MAX / amax
    q = (x.float() * scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scale.reciprocal().squeeze(-1)


def _loop_mm(a, b, offs):
    """a (M, K), b (G, K, N): rows [offs[i-1], offs[i]) of a times b[i]. CPU emulation only."""
    out = a.new_zeros(a.shape[0], b.shape[-1])
    start = 0
    for i, end in enumerate(offs.tolist()):
        out[start:end] = a[start:end] @ b[i]
        start = end
    return out


def scaled_grouped_mm(a, b, scale_a, scale_b, offs, fast_accum):
    """a (M, K) fp8 row-major; b (G, K, N) fp8 column-major (a transposed contiguous tensor); dequantization
    factors scale_a (M,) and scale_b (G, N). Returns (M, N) bf16."""
    if a.is_cuda:
        return torch._scaled_grouped_mm(a, b, scale_a, scale_b, offs=offs, out_dtype=torch.bfloat16, use_fast_accum=fast_accum)
    return _loop_mm(a.float() * scale_a[:, None], b.float() * scale_b[:, None, :], offs).bfloat16()


def grouped_wgrad(a, g, offs):
    """Per group i: a_i^T @ g_i, shape (G, a.shape[1], g.shape[1]), in BF16. The pattern autograd uses for
    torch._grouped_mm's right operand: a 2D x 2D grouped matmul with the groups along the reduced dimension."""
    if a.is_cuda:
        return torch._grouped_mm(a.t(), g, offs=offs)
    out, start = [], 0
    for end in offs.tolist():
        out.append(a[start:end].float().t() @ g[start:end].float())
        start = end
    return torch.stack(out).bfloat16()


@torch._dynamo.allow_in_graph
class FP8Experts(torch.autograd.Function):
    """relu^2 expert MLPs over expert-sorted rows. w_up and w_down are inputs only so their gradients flow;
    their values come from the cached quantized copies."""

    @staticmethod
    def forward(ctx, x, offs, w_up, w_down, up_q, up_s, up_tq, up_ts, down_q, down_s, down_tq, down_ts):
        xq, xs = quant_rows(x)
        h = scaled_grouped_mm(xq, up_q.transpose(-2, -1), xs, up_s, offs, True)        # (R, H)
        a = F.relu(h).square()
        aq, a_s = quant_rows(a)
        out = scaled_grouped_mm(aq, down_q.transpose(-2, -1), a_s, down_s, offs, True)  # (R, D)
        ctx.save_for_backward(x, h, a, offs, up_tq, up_ts, down_tq, down_ts)
        return out

    @staticmethod
    def backward(ctx, go):
        x, h, a, offs, up_tq, up_ts, down_tq, down_ts = ctx.saved_tensors
        go = go.contiguous()
        goq, gos = quant_rows(go)
        ga = scaled_grouped_mm(goq, down_tq.transpose(-2, -1), gos, down_ts, offs, False) # (R, H): go @ w_down
        gh = ga * (2 * F.relu(h))
        ghq, ghs = quant_rows(gh)
        gx = scaled_grouped_mm(ghq, up_tq.transpose(-2, -1), ghs, up_ts, offs, False)    # (R, D): gh @ w_up
        gw_up = grouped_wgrad(x, gh, offs).transpose(-2, -1)                              # (E, H, D)
        gw_down = grouped_wgrad(a, go, offs).transpose(-2, -1)                            # (E, D, H)
        return gx, None, gw_up, gw_down, None, None, None, None, None, None, None, None


@torch.compiler.disable
def _apply_cpu(*args):
    # the CPU emulation loops over groups with .tolist(), so keep it out of compiled graphs
    return FP8Experts.apply(*args)


def _pad(x, counts, align):
    """Regroup rows so each expert's block starts at a multiple of align (zero rows between). Static shapes."""
    rows, groups = x.shape[0], counts.numel()
    counts = counts.to(torch.int64)
    padded = (counts + align - 1) // align * align
    ends = torch.cumsum(padded, 0)
    group = torch.repeat_interleave(torch.arange(groups, device=x.device), counts, output_size=rows)
    dst = (ends - padded)[group] + torch.arange(rows, device=x.device) - (torch.cumsum(counts, 0) - counts)[group]
    buf = x.new_zeros(rows + groups * (align - 1), x.shape[1]).index_copy(0, dst, x)
    return buf, ends.to(torch.int32), dst


CACHED = tuple(f"{n}{s}" for n in ("w_up", "w_down") for s in ("_fp8r", "_fp8r_s", "_fp8rt", "_fp8rt_s"))


def forward(self, x, num_tokens_per_expert):
    """ExpertGroup.forward through FP8Experts. Needs the weight cache (nanochat/weight_cache.py) enabled."""
    cached = [getattr(self, n + "_cached", None) for n in CACHED]
    if any(t is None for t in cached):
        raise RuntimeError("FP8 experts need nanochat.weight_cache.enable(model) after fp8_experts.enable(model)")
    xb = x.bfloat16()
    if ALIGN:
        xb, offs, dst = _pad(xb, num_tokens_per_expert, ALIGN)
    else:
        offs = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)
    out = (FP8Experts.apply if x.is_cuda else _apply_cpu)(xb, offs, self.w_up, self.w_down, *cached)
    if ALIGN:
        out = out.index_select(0, dst)
    return out.type_as(x)


def enable(model):
    """Route every ExpertGroup through FP8Experts (per instance; other models are untouched). Call before
    weight_cache.enable, which then caches each expert weight quantized in both orientations."""
    from nanochat.moe import ExpertGroup
    n = 0
    for m in model.modules():
        if isinstance(m, ExpertGroup):
            m.fp8_rows = True
            m.forward = types.MethodType(forward, m)
            n += 1
    return n
