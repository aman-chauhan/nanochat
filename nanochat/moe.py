"""
Mixture of Experts (MoE) layer for nanochat.

Drop-in replacement for the dense MLP in each transformer block: a learned
sigmoid router sends each token to its top-K experts (out of num_experts),
plus a shared expert that processes all tokens. (No knob for the shared
expert: ablating it at d16 was the largest single-knob quality hit of the
sweep, +0.0044 bpb, and the literature agrees — it is always on.) Total
parameters scale with num_experts while per-token FLOPs stay constant
(iso-FLOP with the dense MLP): expert_hidden = 4*dim/(top_k+1), rounded to 128.

Design choices, benchmarked in dev/moe_bench.py (d24 shapes, H100):
- Scores are applied AFTER the experts. ReLU^2 is homogeneous of degree 2
  (expert(s*x) == s^2 * expert(x)), so pre-multiplying the input — what
  torchtitan's score_before_experts does — would gate by the SQUARED score.
  Applying to the output gates linearly, like DeepSeekV3.
- The score multiply runs in bf16. Scores are gates in (0,1); the fp32
  upcast/downcast round-trip tripled the memory traffic for no benefit.
- Dispatch is an explicit row permutation (see Permute): its backward is the
  inverse permutation, a plain gather, instead of autograd's accumulate-into-
  zeros for x[index]. For top_k <= 2, values and gradients are bit-identical to
  plain indexing, eager and compiled (tests/test_moe_permute.py on CPU;
  scripts/moe_speed_bench.py checks it on GPU). With 3+ slots the order of
  the per-token gradient sum can differ, so only up to rounding.
- Combine is scatter-into-zeros + sum over K slots. This beat index_add_
  (atomics) by ~9% under torch.compile: scatter is a pure permutation (every
  destination written once) and the K-way sum is a clean reduction. It also
  makes the gated expert output round to the compute dtype before the shared
  expert is added, as in eager mode; a fusible gather would skip that rounding.
- Load balancing is DeepSeekV3's auxiliary-loss-free bias nudging, batched
  across all layers into a single all_reduce with no CPU-GPU sync points.
- Expert weights are 3D tensors (num_experts, hidden, dim). Muon's Polar
  Express orthogonalization operates on the last two dims, so the expert dim
  acts as a batch dim and each expert is independently orthogonalized.
- The router gate gets its own optimizer group with a dedicated LR (see
  GPT.setup_optimizer): it is a tiny classifier head feeding a sigmoid, not
  clearly analogous to any other parameter group in the model. Swept at d16:
  0.005 is best; at 0.02+ the learned routing is WORSE than a frozen random
  router, and 0.0025-0.01 is a flat optimum (see dev/LOG.md).
- An FP8 path for the routed experts (torch._scaled_grouped_mm, rowwise
  scales) was implemented and removed: net wall-clock loss at nanochat scales
  (per-microstep quantization overhead exceeds the GEMM savings) and slightly
  worse quality. See dev/moe_fp8.md and dev/LOG.md before re-attempting.

References:
- DeepSeekV3: https://arxiv.org/abs/2412.19437
- Aux-loss-free balancing: https://arxiv.org/abs/2408.15664
- torchtitan MoE (implementation reference): torchtitan/models/moe/moe.py
"""

import json

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nanochat.fp8 import Float8Linear
from nanochat.weight_cache import cast


# Step 4a Stage 2c: code variants. Each entry maps a name to its arguments' allowed values: (low, high) for a
# number, or a tuple of strings. The empty name is the study pin's code path, which must stay unchanged: a
# variant's code runs only under `if self.variant == "<name>":` in the seams below (MoE, TopKRouter, ExpertGroup
# and SharedExpert each hold the variant), or `router.variant` in update_expert_biases (called every training
# step). Seams: TopKRouter.scores_from_logits and route_logits, ExpertGroup.act, SharedExpert.act, MoE.observe,
# MoE.mix, and two hooks in gpt.py that reach MoE layers only: MoE.prenorm (the norm in front of the layer) and
# MoE.init_variant (called after the layer's default init). Code between "# >>> protected" and "# <<< protected"
# is what the speed stack (branch moe-speed) replaces; it must stay exactly as at the code-gate tag, so kept
# variants carry over to the stack unchanged. The runner checks that, and the dense and default-MoE golden tests,
# before any trial with a changed moe.py.
VARIANTS = {}


def check_variant(name, args="{}"):
    """Validates a variant name and its arguments (a JSON object or a dict); returns (name, dict)."""
    args = json.loads(args) if isinstance(args, str) else dict(args)
    assert isinstance(args, dict), f"variant arguments must be a JSON object, got {args!r}"
    if not name:
        assert not args, f"variant arguments given without a variant: {args}"
        return "", {}
    assert name in VARIANTS, f"unknown MoE variant {name!r}; registered: {sorted(VARIANTS)}"
    spec = VARIANTS[name]
    bad = sorted(set(args) - set(spec))
    assert not bad, f"variant {name!r} has no arguments {bad}; allowed: {sorted(spec)}"
    for k, v in args.items():
        allowed = spec[k]
        if isinstance(allowed[0], str):
            assert v in allowed, f"{name}.{k} must be one of {allowed}, got {v!r}"
        else:
            assert isinstance(v, (int, float)) and not isinstance(v, bool) and allowed[0] <= v <= allowed[1], \
                f"{name}.{k}={v!r} is outside {allowed}"
    return name, args


# >>> protected: Linear
class Linear(nn.Linear):
    """Same as gpt.py's Linear (duplicated here to avoid a circular import):
    master weights stay fp32, cast to the activation dtype in forward."""
    CACHED_WEIGHTS = ("weight",)

    def forward(self, x):
        return F.linear(x, cast(self, "weight", x.dtype))
# <<< protected


class TopKRouter(nn.Module):
    """Sigmoid-gated top-K router. Each token independently picks K experts.

    Sigmoid (not softmax) so each expert's score is independent — no
    competition across experts — following DeepSeekV3. The expert_bias buffer
    implements aux-loss-free load balancing: it is added to the scores for the
    top-k SELECTION only, while the returned gating weights use the raw scores,
    so balancing steers which experts fire but never distorts their output.
    """
    def __init__(self, dim, num_experts, top_k, score="sigmoid", logit_scale=1.0):
        super().__init__()
        self.gate = Linear(dim, num_experts, bias=False)  # weight: (E, dim)
        self.num_experts = num_experts
        self.top_k = top_k
        # Step 4a tuning settings (defaults = the study pin): score function and a scale on the logits
        assert score in ("sigmoid", "softmax"), score
        self.score = score
        self.logit_scale = logit_scale
        # Load balancing state (persistent buffers => saved in checkpoints)
        self.fast = False # set by MoE: the speed stack's top-1 selection
        self.count_sort = False # set by MoE: counts from a one-hot instead of histc
        self.register_buffer("expert_bias", torch.zeros(num_experts))
        self.register_buffer("tokens_per_expert_counter", torch.zeros(num_experts))

    def forward(self, x):
        """
        Args:
            x: (T, dim) flattened token representations
        Returns:
            top_scores:            (T, K)  gating weights of the selected experts, fp32 in (0,1)
            selected_experts:      (T, K)  indices of the selected experts
            num_tokens_per_expert: (E,)    how many (token, slot) pairs each expert received
        """
        return self.route(x)[:3]

    def scores(self, x):
        """(T, E) fp32 routing scores. The default (sigmoid, logit scale 1) is the study pin's computation."""
        return self.scores_from_logits(self.gate(x))

    def scores_from_logits(self, logits):
        """Seam: the gate's logits (T, E) -> fp32 scores. The speed stack computes the logits inside the shared
        expert's first matmul and calls route_logits, so variants that act on logits or scores belong here."""
        scores = logits                          # (T, E)
        if self.logit_scale != 1.0:
            scores = scores * self.logit_scale
        if self.score == "softmax":
            return torch.softmax(scores.float(), dim=-1)
        return torch.sigmoid(scores.float())     # fp32: routing decisions are cheap (T*E) and tie-prone, keep them exact

    def route(self, x):
        """forward() plus the full (T, E) scores, which the sequence-wise balance loss needs."""
        return self.route_logits(self.gate(x))

    def route_logits(self, logits):
        """Seam: route() from the gate's logits (T, E)."""
        scores = self.scores_from_logits(logits)
        # Bias affects expert SELECTION but not the gating weights
        biased_scores = scores + self.expert_bias
        selected_experts = self.select(biased_scores)  # (T, K)
        top_scores = scores.gather(dim=-1, index=selected_experts)  # (T, K)
        # Histogram of assignments, stays on GPU (no CPU sync); sums to T*K
        if self.count_sort: # exact integer counts from a one-hot, no histc (histc has no deterministic version)
            num_tokens_per_expert = F.one_hot(selected_experts.view(-1), self.num_experts).sum(dim=0).float()
        else:
            num_tokens_per_expert = torch.histc(
                selected_experts.float().view(-1),
                bins=self.num_experts, min=0, max=self.num_experts,
            )
        # Accumulate token counts for the balancing update (training only, so
        # that val/inference forwards don't contaminate the balancing signal)
        if self.training:
            self.tokens_per_expert_counter += num_tokens_per_expert
        return top_scores, selected_experts, num_tokens_per_expert, scores

    # >>> protected: TopKRouter.select
    def select(self, biased_scores):
        """(T, K) indices of the selected experts. The speed stack replaces topk by argmax for top_k = 1."""
        # sorted=False: we don't care about the order of the K winners, skip the sort
        if self.fast and self.top_k == 1:
            # Speed stack (top1max): argmax documents first-index ties; topk's tie order is unspecified
            return biased_scores.argmax(dim=-1, keepdim=True)
        _, selected_experts = torch.topk(biased_scores, k=self.top_k, dim=-1, sorted=False)
        return selected_experts
    # <<< protected


# >>> protected: Permute
class Permute(torch.autograd.Function):
    """Reorder the rows of x: out = x[perm]. perm must be a permutation of all rows,
    and inv_perm its inverse. The backward is grad[inv_perm], a plain gather, because
    every row of x lands in exactly one row of out. Autograd's own backward for
    x[perm] cannot assume that, so it accumulates into a zeroed buffer."""
    @staticmethod
    def forward(ctx, x, perm, inv_perm):
        ctx.save_for_backward(inv_perm)
        return x.index_select(0, perm)

    @staticmethod
    def backward(ctx, grad):
        inv_perm, = ctx.saved_tensors
        return grad.index_select(0, inv_perm), None, None

# <<< protected


def _is_fp8(module):
    return isinstance(module, Float8Linear)


def relu2(h):
    """The pin's expert activation, relu^2."""
    return F.relu(h).square()


# Step 4: recompute the experts' activation in backward instead of saving it. base_train sets this (--moe-recompute-act)
RECOMPUTE_ACT = False


def _save_matmuls_only():
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
    matmuls = (torch.ops.aten.mm.default, torch.ops.aten._grouped_mm.default)
    return create_selective_checkpoint_contexts(
        lambda ctx, op, *args, **kwargs: CheckpointPolicy.MUST_SAVE if op in matmuls else CheckpointPolicy.PREFER_RECOMPUTE)


def expert_mlp(fn, *args):
    """fn(*args), an expert MLP. With RECOMPUTE_ACT it runs under selective activation checkpointing: the matmuls'
    outputs are saved and the rest, the activation, is recomputed in backward from them. Compiled, the activation's
    input and output are both saved otherwise, so this frees one (rows, hidden) tensor per expert MLP; for the routed
    experts the expert-sorted copy of their input is recomputed too (from the unsorted rows, which are saved anyway).
    The same ops run again on the same inputs, so the values are the same."""
    if not (RECOMPUTE_ACT and torch.is_grad_enabled()):
        return fn(*args)
    return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False, context_fn=_save_matmuls_only)


# >>> protected: run_experts
def run_experts_grouped_mm(w_up, w_down, x, num_tokens_per_expert, act=relu2):
    """All experts in one kernel per projection via torch._grouped_mm.

    x must be sorted by expert: rows [0, offsets[0]) belong to expert 0, etc.
    The token distribution lives in the VALUES of offsets, not in any tensor
    shape, so all shapes are static and torch.compile(dynamic=False) is happy.

    Args:
        w_up:   (E, H, D) stacked up-projections (fp32 master weights)
        w_down: (E, D, H) stacked down-projections
        x:      (R, D) expert-sorted rows, R = T * top_k
        num_tokens_per_expert: (E,) rows per expert, sums to R
    Returns:
        (R, D) in x's dtype
    """
    offsets = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)  # (E,)
    # grouped_mm is bf16-only and wants the right operand column-major over the
    # last two dims — transpose of a contiguous tensor gives exactly that view.
    h = torch._grouped_mm(x.bfloat16(), w_up.bfloat16().transpose(-2, -1), offs=offsets)  # (R, H)
    h = act(h)
    out = torch._grouped_mm(h, w_down.bfloat16().transpose(-2, -1), offs=offsets)  # (R, D)
    return out.type_as(x)


@torch.compiler.disable
def run_experts_for_loop(w_up, w_down, x, num_tokens_per_expert, act=relu2):
    """Fallback for CPU/MPS where grouped_mm isn't available. The .tolist()
    is a device sync, hence @torch.compiler.disable; only used off-CUDA."""
    token_counts = [int(c) for c in num_tokens_per_expert.tolist()]
    chunks = torch.split(x, token_counts, dim=0)
    outputs = []
    for i, chunk in enumerate(chunks):
        # No empty-chunk skip: matmul with (0, dim) tensors is valid and produces
        # zero gradients (vs None), which the optimizer needs for stacking.
        h = chunk @ w_up[i].to(chunk.dtype).T
        h = act(h)
        h = h @ w_down[i].to(chunk.dtype).T
        outputs.append(h)
    return torch.cat(outputs, dim=0)
# <<< protected


class ExpertGroup(nn.Module):
    """N independent expert MLPs stored as stacked 3D weight tensors."""
    CACHED_WEIGHTS = ("w_up", "w_down")
    CAST_TO_BF16_ON_CUDA = True # grouped_mm is bf16-only

    def __init__(self, dim, expert_hidden_dim, num_experts):
        super().__init__()
        self.num_experts = num_experts
        self.w_up = nn.Parameter(torch.empty(num_experts, expert_hidden_dim, dim))
        self.w_down = nn.Parameter(torch.empty(num_experts, dim, expert_hidden_dim))

    def act(self, h):
        """Seam: the routed experts' activation on the hidden rows (R, H). "" = relu^2."""
        return relu2(h)

    # >>> protected: ExpertGroup.forward
    def forward(self, x, num_tokens_per_expert, perm=None):
        # The casts here are the ones the run_experts_* functions would make (theirs become no-ops),
        # hoisted so nanochat/weight_cache.py can serve them once per step when its cache is on.
        # perm = (order, inverse): x is not yet expert-sorted, and the sort runs inside expert_mlp, so that with
        # RECOMPUTE_ACT the sorted copy is recomputed in backward rather than saved
        run = run_experts_grouped_mm if x.is_cuda else run_experts_for_loop
        dtype = torch.bfloat16 if x.is_cuda else x.dtype
        w_up, w_down = cast(self, "w_up", dtype), cast(self, "w_down", dtype)
        if perm is None:
            return expert_mlp(lambda w1, w2, x, n: run(w1, w2, x, n, self.act), w_up, w_down, x, num_tokens_per_expert)
        return expert_mlp(lambda w1, w2, x, n, o, i: run(w1, w2, Permute.apply(x, o, i), n, self.act),
                          w_up, w_down, x, num_tokens_per_expert, *perm)
    # <<< protected


class SharedExpert(nn.Module):
    """Dense MLP shared expert — processes ALL tokens, no routing (DeepSeekV3).
    Provides baseline capacity for every token; the routed experts specialize."""
    def __init__(self, dim, expert_hidden_dim):
        super().__init__()
        self.w_up = Linear(dim, expert_hidden_dim, bias=False)
        self.w_down = Linear(expert_hidden_dim, dim, bias=False)

    def act(self, h):
        """Seam: the shared expert's activation on its hidden rows (T, H). "" = relu^2."""
        return relu2(h)

    # >>> protected: SharedExpert.forward
    def forward(self, x):
        if RECOMPUTE_ACT and not (_is_fp8(self.w_up) or _is_fp8(self.w_down)):
            # the weight casts stay outside expert_mlp's recomputation (with the weight cache, served once per step)
            w_up, w_down = cast(self.w_up, "weight", x.dtype), cast(self.w_down, "weight", x.dtype)
            return expert_mlp(lambda w1, w2, x: F.linear(self.act(F.linear(x, w1)), w2), w_up, w_down, x)
        h = self.act(self.w_up(x))
        return self.w_down(h)
    # <<< protected


class MoE(nn.Module):
    """Mixture of Experts layer — iso-FLOP replacement for the dense MLP.

    Per token: shared expert + top_k routed experts, outputs summed.
    """
    def __init__(self, config):
        super().__init__()
        dim = config.n_embd
        self.top_k = config.top_k
        # Iso-FLOP sizing: active experts per token = top_k routed + 1 shared,
        # each with hidden H = 4*dim / active, rounded to 128 for tensor cores.
        # (At d24: 4*1536/3 = 2048 exactly, the rounding is a no-op.)
        active_experts = config.top_k + 1
        expert_hidden_dim = round(4 * dim / active_experts / 128) * 128
        self.expert_hidden_dim = expert_hidden_dim
        self.router = TopKRouter(dim, config.num_experts, config.top_k,
                                 score=config.moe_router_score, logit_scale=config.moe_router_logit_scale)
        self.experts = ExpertGroup(dim, expert_hidden_dim, config.num_experts)
        self.shared_expert = SharedExpert(dim, expert_hidden_dim)
        # Step 4a tuning settings (defaults = the study pin)
        self.routed_scale = config.moe_routed_scale  # multiplies the gated routed output
        self.aux_coeff = config.moe_aux_coeff        # sequence-wise balance loss weight (0 = off)
        # Step 4a Stage 2c code variant ("" = the pin's code path); the router holds it too, for the balancing step
        self.variant, self.variant_args = check_variant(config.moe_variant, config.moe_variant_args)
        for m in (self.router, self.experts, self.shared_expert):
            m.variant, m.variant_args = self.variant, self.variant_args
        self.count_sort = self.router.count_sort = config.moe_count_sort
        self.router_shared = config.moe_router_shared
        self.fast = self.router.fast = config.moe_fast # Step 4 speed stack (branch moe-speed, session C), see forward()

    def prenorm(self, x):
        """The norm in front of this layer, called by Block.forward. "" = the pin's RMSNorm (gpt.norm)."""
        return F.rms_norm(x, (x.size(-1),))

    def init_variant(self, s):
        """Called by GPT.init_weights after this layer's default init (s = the attention init bound). "" = no change."""
        pass

    def observe(self, routed_output, num_tokens_per_expert):
        """Seam: sees the routed experts' outputs (R, D), expert-sorted and before gating, with the rows per
        expert (E,), e.g. to keep per-expert statistics in buffers. "" = nothing."""
        pass

    def mix(self, routed, shared):
        """Seam: the layer's output from the routed output (T, D; gated, summed over slots) and the shared
        expert's (T, D). "" = their sum."""
        return routed + shared

    def forward(self, x):
        # x: (B, S, D). Notation: T = B*S tokens, K = top_k, E = num_experts.
        B, S, D = x.shape
        x_flat = x.view(-1, D)  # (T, D)

        # Route: each token picks its top-K experts
        use_aux = self.aux_coeff > 0 and self.training
        # >>> protected: MoE dispatch (route, permute, experts, combine; the speed stack replaces this block)
        shared_output = None
        if self.fast and self.router_shared and not _is_fp8(self.shared_expert.w_up):
            # Speed stack (router_shared): the router's E logits come out of the shared expert's first matmul. Both
            # read x_flat, so one GEMM of width hidden + E replaces two (and one for the input gradient). BF16 only.
            se, r = self.shared_expert, self.router
            hidden = se.w_up.weight.shape[0]
            up = F.linear(x_flat, torch.cat([cast(se.w_up, "weight", x_flat.dtype), cast(r.gate, "weight", x_flat.dtype)]))
            top_scores, selected_experts, num_tokens_per_expert, scores = r.route_logits(up[:, hidden:])
            shared_output = se.w_down(se.act(up[:, :hidden]))
        elif use_aux:
            top_scores, selected_experts, num_tokens_per_expert, scores = self.router.route(x_flat)
        else:
            top_scores, selected_experts, num_tokens_per_expert = self.router(x_flat)

        # Permute: sort the T*K (token, slot) assignments by expert id so each
        # expert's tokens form one contiguous block for grouped_mm.
        # stable=True keeps original token order within each expert's block.
        # The flat index enumerates (token 0 slot 0), (token 0 slot 1), (token 1 slot 0), ...
        if self.count_sort:
            # Counting sort: each assignment's row in expert order is its expert's start plus its rank among that
            # expert's assignments in flat order, which is exactly the stable argsort's permutation
            flat = selected_experts.view(-1)
            onehot = F.one_hot(flat, self.router.num_experts)                          # (T*K, E)
            rank = (onehot.cumsum(dim=0) * onehot).sum(dim=1) - 1                        # (T*K,)
            counts = num_tokens_per_expert.long()
            inverse = (counts.cumsum(dim=0) - counts)[flat] + rank                       # (T*K,)
            order = torch.empty_like(inverse)
            order[inverse] = torch.arange(inverse.numel(), device=inverse.device)       # (T*K,)
        else:
            order = torch.argsort(selected_experts.view(-1), stable=True)                 # (T*K,)
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.numel(), device=order.device)             # (T*K,)
        scores_sorted = Permute.apply(top_scores.view(-1), order, inverse)            # (T*K,)
        if self.routed_scale != 1.0:
            scores_sorted = scores_sorted * self.routed_scale
        # One row per (token, slot), in that flat order. With K=1 this is x_flat itself.
        x_slots = x_flat if self.top_k == 1 else x_flat.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, D)
        # (with RECOMPUTE_ACT the experts sort x_slots themselves, inside their recomputed part)
        routed_input = None if RECOMPUTE_ACT else Permute.apply(x_slots, order, inverse)  # (T*K, D)

        # Shared expert: launched before the routed experts since it has no
        # data dependency on the routing — the kernels can overlap on the GPU
        if shared_output is None:
            shared_output = self.shared_expert(x_flat)

        # Expert MLPs on the expert-sorted rows, gated by their scores on the way out
        if RECOMPUTE_ACT:
            routed_output = self.experts(x_slots, num_tokens_per_expert, perm=(order, inverse))  # (T*K, D)
        else:
            routed_output = self.experts(routed_input, num_tokens_per_expert)  # (T*K, D)
        self.observe(routed_output, num_tokens_per_expert)
        routed_output = routed_output * scores_sorted.unsqueeze(-1).to(routed_output.dtype)

        # Combine: un-permute the rows back to their original (token, slot)
        # positions in a zeros buffer, then sum the K contributions per token.
        # (Not a gather: see the module docstring on rounding.)
        if self.fast:
            # Speed stack (fused): the combine is the inverse permutation too. Equal up to rounding when compiled
            combined = Permute.apply(routed_output, inverse, order)                  # (T*K, D)
            output = combined if self.top_k == 1 else combined.view(B * S, self.top_k, D).sum(dim=1)
        else:
            combined = torch.zeros(B * S * self.top_k, D, dtype=routed_output.dtype, device=routed_output.device)
            combined[order] = routed_output                          # (T*K, D)
            output = combined.view(B * S, self.top_k, D).sum(dim=1)  # (T, D)
        # <<< protected

        output = self.mix(output, shared_output)
        if use_aux:
            aux = sequence_balance_loss(scores, selected_experts, B, S, self.router.num_experts, self.top_k)
            output = AuxLoss.apply(output, aux * self.aux_coeff)
        return output.view(B, S, D)


# The main loss is divided by the gradient-accumulation steps before backward; base_train sets this to match,
# so the balance loss weighs the same whatever the micro-batching.
AUX_LOSS_GRAD_SCALE = 1.0


class AuxLoss(torch.autograd.Function):
    """Adds aux's gradient (AUX_LOSS_GRAD_SCALE) without changing the output, so the balance loss needs no
    plumbing through GPT.forward (the same trick as Megatron's MoEAuxLossAutoScaler)."""
    @staticmethod
    def forward(ctx, output, aux):
        ctx.aux_dtype, ctx.aux_device = aux.dtype, aux.device
        return output.view_as(output)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, torch.full((), AUX_LOSS_GRAD_SCALE, dtype=ctx.aux_dtype, device=ctx.aux_device)


def sequence_balance_loss(scores, selected_experts, B, S, E, K):
    """DeepSeek-V3's complementary sequence-wise balance loss (eqs. 17-20), averaged over the B sequences:
    sum_i f_i * P_i with f_i = E/(K*S) * (tokens of the sequence choosing expert i) and P_i the mean of the
    expert's normalized score over the sequence. Only P carries gradient (to the router)."""
    s = scores.view(B, S, E)
    p = (s / s.sum(dim=-1, keepdim=True)).mean(dim=1)                                     # (B, E)
    chosen = torch.zeros(B * S, E, device=scores.device, dtype=s.dtype).scatter_(1, selected_experts, 1.0)
    f = chosen.view(B, S, E).sum(dim=1) * (E / (K * S))                                   # (B, E)
    return (f * p).sum(dim=-1).mean()


@torch.no_grad()
def update_expert_biases(routers, coeff=1e-3, rule="sign"):
    """Auxiliary-loss-free load balancing update (DeepSeekV3), batched over layers.

    Underloaded experts get +coeff on their selection bias, overloaded -coeff.
    sign() makes the update discrete, avoiding drift; centering keeps the bias
    zero-mean. One stacked all_reduce for all layers, and no CPU-GPU syncs
    (sign(0) = 0 handles the counters-are-all-zero case for free).

    Call once per training step, before optimizer.step().
    """
    if len(routers) == 0:
        return
    counters = torch.stack([r.tokens_per_expert_counter for r in routers])  # (L, E)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(counters)  # sum token counts across ranks, one op for all layers
    mean_counts = counters.mean(dim=-1, keepdim=True)                       # (L, 1)
    biases = torch.stack([r.expert_bias for r in routers])                  # (L, E)
    if rule == "sign":
        biases = biases + coeff * torch.sign(mean_counts - counters)
    elif rule == "proportional": # Step 4a option: step in proportion to the relative load error
        biases = biases + coeff * (mean_counts - counters) / mean_counts.clamp(min=1)
    else:
        raise ValueError(f"unknown balancing rule {rule}")
    biases = biases - biases.mean(dim=-1, keepdim=True)  # center to prevent drift
    for i, router in enumerate(routers):
        router.expert_bias.copy_(biases[i])
        router.tokens_per_expert_counter.zero_()


@torch.no_grad()
def compute_moe_stats(routers):
    """Routing statistics for logging. Uses this rank's local counts.
    Call BEFORE update_expert_biases (which resets the counters).
    Contains .item() calls (CPU syncs) — call sparingly, e.g. every 100 steps."""
    if len(routers) == 0:
        return {}
    counters = torch.stack([r.tokens_per_expert_counter for r in routers]).float()  # (L, E)
    biases = torch.stack([r.expert_bias for r in routers]).float()                  # (L, E)
    # Load imbalance: coefficient of variation (std/mean) per layer, averaged.
    # 0 = perfectly balanced; 1 = std as large as the mean (severe imbalance).
    counts_mean = counters.mean(dim=-1).clamp(min=1)
    load_imbalance = (counters.std(dim=-1) / counts_mean).mean().item()
    stats = {
        "moe/load_imbalance": load_imbalance,
        "moe/expert_bias_std": biases.std().item(),
        "moe/expert_bias_absmax": biases.abs().max().item(),
    }
    return stats
