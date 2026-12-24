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
- Combine is scatter-into-zeros + sum over K slots. This beat index_add_
  (atomics) by ~9% under torch.compile: scatter is a pure permutation (every
  destination written once) and the K-way sum is a clean reduction.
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
VARIANTS = {
    # default_vectors (Default MoE, 2504.12463): an unselected expert e adds dv_alpha * s_e * EMA(e's mean output)
    # to the combine, so the router gets a gradient for every expert on every token (a buffer, no parameters)
    "default_vectors": {"dv_alpha": (0.0, 2.0), "dv_beta": (0.5, 0.9999)},
    # router_zloss (ST-MoE 2202.08906, OLMoE 2409.02060): z_coeff * mean(logit^2) ("sq") or mean(logsumexp^2) ("lse")
    "router_zloss": {"z_coeff": (0.0, 0.1), "z_kind": ("sq", "lse")},
    # gate_logit_norm (Skywork-MoE 2406.06563): sigmoid(gln_lam * standardized logits), per token
    "gate_logit_norm": {"gln_lam": (0.25, 2.0)},
    # router_wd: decoupled weight decay on the router's gate, applied in the balancing step (the router has none)
    "router_wd": {"rwd": (0.0, 0.01)},
    # expert_hidden_rmsnorm (DECO's NormSiLU, RMS part only): weight-free RMS norm of the hidden before relu^2
    # hrms_impl "detach": the same forward, with the RMS treated as a constant in backward (no second reduction over
    # the hidden; s2c_r25_hrms helped at equal steps, -0.003627 vs -0.003299, but ran 1.9% slower)
    "expert_hidden_rmsnorm": {"hrms_scale": (0.25, 4.0), "hrms_where": ("routed", "both"), "hrms_impl": ("norm", "detach")},
    # relu_p: relu(h)^p in place of relu^2; relu_impl "mul" computes p = 2.5 as r * r * sqrt(r) and p = 3 as r * r * r
    # (pow with a fractional power cost 2% step time at p = 2.5)
    "relu_p": {"relu_p": (1.0, 3.0), "relu_where": ("routed", "both"), "relu_impl": ("pow", "mul")},
    # router_wd + expert_hidden_rmsnorm together (the two first-pass near-misses)
    "rwd_hrms": {"rwd": (0.0, 0.01), "hrms_scale": (0.25, 4.0), "hrms_where": ("routed", "both"), "hrms_impl": ("norm", "detach")},
    # router_zero_init (MSSP): router gate re-initialized uniform(+-rzi * s), near zero, after the default init
    "router_zero_init": {"rzi": (0.0, 0.05)},
    # gate_floor: a selected expert's gate is gf + (1 - gf) * s, so no selected expert's output collapses to zero
    "gate_floor": {"gf": (0.0, 0.5)},
    # gate_revive: an expert whose mean gate over the step is below rev_thr gets +rev_step on a gate-only logit bias
    # (a buffer; the selection is unchanged); above it the bias decays by rev_step toward 0
    "gate_revive": {"rev_thr": (0.0, 0.9), "rev_step": (0.0, 0.1)},
    # qb_balance (MSSP / EQB): the selection bias moves qb_rate of the way to the bias that gives every expert exactly
    # K/E of the last micro-batch's tokens (a quantile of its margins), in place of the sign step
    "qb_balance": {"qb_rate": (0.01, 1.0), "qb_stride": (1, 64)},
    # edge_bias_step: the first and last MoE layers' balancing steps are ebs_mult times the others' (OLMoE layer 0)
    "edge_bias_step": {"ebs_mult": (1.0, 10.0)},
    # bias_clamp / bias_decay: the selection bias is clamped to +-bclamp, or shrunk by (1 - bdecay), every step
    "bias_clamp": {"bclamp": (0.005, 1.0)},
    "bias_decay": {"bdecay": (0.0, 0.1)},
    # routed_shared_norm: the routed output times (rms(shared) / rms(routed))^rsn_pow over the micro-batch, detached
    "routed_shared_norm": {"rsn_pow": (0.0, 1.0)},
    # w_down_init: nonzero w_down at init, uniform(+-wdi * s) (default init: zeros)
    "w_down_init": {"wdi": (0.0, 1.0), "wdi_where": ("routed", "both")},
    # act_fn: other weight-free activations; leaky_relu2 is l * |l| with l = leaky_relu(h, leak)
    "act_fn": {"act": ("gelu", "silu", "leaky_relu2"), "leak": (0.0, 0.5), "act_where": ("routed", "both")},
    # global_aux (Demons, 2501.11873): balance loss with f_i and P_i over the whole micro-batch, not per sequence
    "global_aux": {"ga_coeff": (0.0, 0.01)},
    # last_routed_boost: the last MoE layer's routed output times lrb (j7: routed/shared RMS ratio 0.44 there, 0.7-1.2
    # elsewhere). A buffer on each router, 1 except the last layer's, set in the balancing step (which sees the order)
    "last_routed_boost": {"lrb": (0.5, 4.0)},
    # adaptive_bias_step: each layer's balancing step times clamp(max load / mean load, 1, abs_cap)^abs_gamma, so the
    # most imbalanced layers (j7: layer 6 at 2.07) correct faster
    "adaptive_bias_step": {"abs_gamma": (0.0, 4.0), "abs_cap": (1.0, 10.0)},
}
# Which variants include each idea: a variant that builds on a kept idea lists it here too.
DV = ("default_vectors",)
ZL = ("router_zloss",)
GLN = ("gate_logit_norm",)
RWD = ("router_wd", "rwd_hrms")
HRMS = ("expert_hidden_rmsnorm", "rwd_hrms")
RELUP = ("relu_p",)
RZI = ("router_zero_init",)
GF = ("gate_floor",)
REV = ("gate_revive",)
QB = ("qb_balance",)
EBS = ("edge_bias_step",)
BCL = ("bias_clamp",)
BDC = ("bias_decay",)
RSN = ("routed_shared_norm",)
WDI = ("w_down_init",)
ACT = ("act_fn",)
GA = ("global_aux",)
LRB = ("last_routed_boost",)
ABS = ("adaptive_bias_step",)
# Built on the kept relu_p (s2c_relu_p2.5_mul: relu^2.5 via relu_impl "mul" in the routed experts): "relu_p+<idea>"
# runs relu_p and <idea> together and takes both's arguments (give relu_p 2.5, relu_where "routed", relu_impl "mul").
_ON_RELUP = {"router_wd": "RWD", "expert_hidden_rmsnorm": "HRMS", "router_zero_init": "RZI", "gate_floor": "GF",
             "gate_revive": "REV", "qb_balance": "QB", "edge_bias_step": "EBS", "bias_clamp": "BCL", "bias_decay": "BDC",
             "routed_shared_norm": "RSN", "w_down_init": "WDI", "global_aux": "GA", "last_routed_boost": "LRB",
             "adaptive_bias_step": "ABS"}
for _idea, _tuple in _ON_RELUP.items():
    VARIANTS["relu_p+" + _idea] = {**VARIANTS["relu_p"], **VARIANTS[_idea]}
    globals()[_tuple] += ("relu_p+" + _idea,)
    RELUP += ("relu_p+" + _idea,)
VARIANTS["relu_p+rwd_hrms"] = {**VARIANTS["relu_p"], **VARIANTS["rwd_hrms"]}  # the two first-pass near-misses on relu_p
RWD, HRMS, RELUP = RWD + ("relu_p+rwd_hrms",), HRMS + ("relu_p+rwd_hrms",), RELUP + ("relu_p+rwd_hrms",)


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
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))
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
        if self.variant in ZL and self.training and torch.is_grad_enabled():
            z = scores.float()
            z = z.square() if self.variant_args.get("z_kind", "sq") == "sq" else torch.logsumexp(z, dim=-1).square()
            self._v_zloss = z.mean()             # applied in MoE.mix
        if self.variant in GLN:
            z = scores.float()
            scores = self.variant_args.get("gln_lam", 1.0) * (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-6)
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
        if self.variant in DV:
            self._v_scores, self._v_selected = scores, selected_experts  # for the default vectors in MoE.mix
        if self.variant in REV:  # gate-only logit bias of each selected expert; mean gate per expert for the step
            top_logits = (logits.float() * self.logit_scale).gather(dim=-1, index=selected_experts)
            top_scores = torch.sigmoid(top_logits + self.v_gbias[selected_experts])
            if self.training:
                self.v_gsum.index_add_(0, selected_experts.view(-1), top_scores.detach().view(-1))
        if self.variant in GF:
            gf = self.variant_args.get("gf", 0.2)
            top_scores = gf + (1 - gf) * top_scores
        if self.variant in QB and self.training:
            self._v_qb_scores = scores.detach()  # the last micro-batch's scores, for the bias in update_expert_biases
        if self.variant in GA and self.training and torch.is_grad_enabled():
            self._v_scores, self._v_selected = scores, selected_experts  # for the global balance loss in MoE.mix
        # Histogram of assignments, stays on GPU (no CPU sync); sums to T*K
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
        _, selected_experts = torch.topk(biased_scores, k=self.top_k, dim=-1, sorted=False)
        return selected_experts
    # <<< protected


def relu2(h):
    """The pin's expert activation, relu^2."""
    return F.relu(h).square()


def variant_act(m, h):
    """The activation of a variant (relu^2 for the pin), for ExpertGroup.act and SharedExpert.act."""
    if m.variant in HRMS:
        if m.variant_args.get("hrms_impl", "norm") == "detach":
            with torch.no_grad():
                c = torch.rsqrt(h.float().square().mean(dim=-1, keepdim=True) + torch.finfo(h.dtype).eps) * m.variant_args.get("hrms_scale", 1.0)  # F.rms_norm's eps
            h = h * c.to(h.dtype)
        else:
            h = F.rms_norm(h, (h.size(-1),)) * m.variant_args.get("hrms_scale", 1.0)
    if m.variant in RELUP:
        p = m.variant_args.get("relu_p", 2.0)
        if m.variant_args.get("relu_impl", "pow") == "mul" and p in (2.5, 3.0):
            r = F.relu(h)
            # clamp: sqrt's gradient is infinite at 0, and r * r is 0 there
            return r * r * (r if p == 3.0 else r.clamp_min(1e-12).sqrt())
        return F.relu(h).pow(p)
    if m.variant in ACT:
        act = m.variant_args.get("act", "gelu")
        if act == "gelu":
            return F.gelu(h)
        if act == "silu":
            return F.silu(h)
        l = F.leaky_relu(h, m.variant_args.get("leak", 0.1))
        return l * l.abs()
    return relu2(h)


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
    def __init__(self, dim, expert_hidden_dim, num_experts):
        super().__init__()
        self.num_experts = num_experts
        self.w_up = nn.Parameter(torch.empty(num_experts, expert_hidden_dim, dim))
        self.w_down = nn.Parameter(torch.empty(num_experts, dim, expert_hidden_dim))

    def act(self, h):
        """Seam: the routed experts' activation on the hidden rows (R, H). "" = relu^2."""
        return variant_act(self, h)

    # >>> protected: ExpertGroup.forward
    def forward(self, x, num_tokens_per_expert):
        if x.is_cuda:
            return run_experts_grouped_mm(self.w_up, self.w_down, x, num_tokens_per_expert, self.act)
        return run_experts_for_loop(self.w_up, self.w_down, x, num_tokens_per_expert, self.act)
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
        if "both" in (self.variant_args.get("hrms_where"), self.variant_args.get("relu_where"), self.variant_args.get("act_where")):
            return variant_act(self, h)
        return relu2(h)

    # >>> protected: SharedExpert.forward
    def forward(self, x):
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

    def prenorm(self, x):
        """The norm in front of this layer, called by Block.forward. "" = the pin's RMSNorm (gpt.norm)."""
        return F.rms_norm(x, (x.size(-1),))

    def init_variant(self, s):
        """Called by GPT.init_weights after this layer's default init (s = the attention init bound). "" = no change."""
        if self.variant in DV:  # EMA of each expert's mean output, (E, D); not saved in checkpoints
            w = self.experts.w_up
            self.register_buffer("dv_ema", torch.zeros(w.size(0), w.size(2), device=w.device), persistent=False)
        if self.variant in RZI:
            a = self.variant_args.get("rzi", 1e-3) * s
            torch.nn.init.uniform_(self.router.gate.weight, -a, a)
        if self.variant in WDI:
            a = self.variant_args.get("wdi", 0.1) * s
            torch.nn.init.uniform_(self.experts.w_down, -a, a)
            if self.variant_args.get("wdi_where", "routed") == "both":
                torch.nn.init.uniform_(self.shared_expert.w_down.weight, -a, a)
        if self.variant in LRB:  # routed-output multiplier; the balancing step sets the last layer's to lrb
            self.router.register_buffer("v_lrb", torch.ones((), device=self.router.expert_bias.device), persistent=False)
        if self.variant in REV:  # gate-only logit bias and the step's gate sums, (E,) each; not saved in checkpoints
            E, dev = self.router.num_experts, self.router.expert_bias.device
            self.router.register_buffer("v_gbias", torch.zeros(E, device=dev), persistent=False)
            self.router.register_buffer("v_gsum", torch.zeros(E, device=dev), persistent=False)

    def observe(self, routed_output, num_tokens_per_expert):
        """Seam: sees the routed experts' outputs (R, D), expert-sorted and before gating, with the rows per
        expert (E,), e.g. to keep per-expert statistics in buffers. "" = nothing."""
        if self.variant in DV and self.training:
            with torch.no_grad():
                beta = self.variant_args.get("dv_beta", 0.95)
                E = num_tokens_per_expert.size(0)
                ends = torch.cumsum(num_tokens_per_expert, dim=0).long()                  # (E,)
                rows = torch.arange(routed_output.size(0), device=ends.device)
                expert_of_row = torch.searchsorted(ends, rows, right=True).clamp(max=E - 1)  # (R,)
                sums = torch.zeros_like(self.dv_ema).index_add_(0, expert_of_row, routed_output.float())
                n = num_tokens_per_expert.float().unsqueeze(-1)
                ema = beta * self.dv_ema + (1 - beta) * sums / n.clamp(min=1)
                self.dv_ema.copy_(torch.where(n > 0, ema, self.dv_ema))

    def mix(self, routed, shared):
        """Seam: the layer's output from the routed output (T, D; gated, summed over slots) and the shared
        expert's (T, D). "" = their sum."""
        if self.variant in RSN:  # pull the routed output's scale toward the shared expert's (micro-batch RMS, detached)
            with torch.no_grad():
                ratio = shared.float().square().mean().sqrt() / (routed.float().square().mean().sqrt() + 1e-6)
                ratio = ratio.clamp(0.25, 4.0).pow(self.variant_args.get("rsn_pow", 0.5))
            routed = routed * ratio.to(routed.dtype)
        if self.variant in LRB:
            routed = routed * self.router.v_lrb.to(routed.dtype)
        out = routed + shared
        if self.variant in GA and self.training and torch.is_grad_enabled():
            r = self.router
            s = r._v_scores                                                             # (T, E) fp32
            T, E = s.shape
            p = (s / s.sum(dim=-1, keepdim=True)).mean(dim=0)                            # (E,)
            f = torch.zeros_like(s).scatter_(1, r._v_selected, 1.0).mean(dim=0) * (E / r.top_k)
            out = AuxLoss.apply(out, (f * p).sum() * self.variant_args.get("ga_coeff", 1e-4))
        if self.variant in DV:  # unselected experts' default vectors, weighted by their scores (gradient to the router)
            r = self.router
            unselected = r._v_scores.scatter(1, r._v_selected, 0.0)                      # (T, E) fp32
            dv = unselected @ self.dv_ema * (self.variant_args.get("dv_alpha", 0.15) * self.routed_scale)
            out = out + dv.to(out.dtype)
        if self.variant in ZL and self.training and torch.is_grad_enabled():
            out = AuxLoss.apply(out, self.router._v_zloss * self.variant_args.get("z_coeff", 1e-3))
        return out

    def forward(self, x):
        # x: (B, S, D). Notation: T = B*S tokens, K = top_k, E = num_experts.
        B, S, D = x.shape
        x_flat = x.view(-1, D)  # (T, D)

        # Route: each token picks its top-K experts
        use_aux = self.aux_coeff > 0 and self.training
        # >>> protected: MoE dispatch (route, permute, experts, combine; the speed stack replaces this block)
        if use_aux:
            top_scores, selected_experts, num_tokens_per_expert, scores = self.router.route(x_flat)
        else:
            top_scores, selected_experts, num_tokens_per_expert = self.router(x_flat)

        # Permute: sort the T*K (token, slot) assignments by expert id so each
        # expert's tokens form one contiguous block for grouped_mm.
        # stable=True keeps original token order within each expert's block.
        token_indices_sorted = torch.argsort(selected_experts.view(-1), stable=True)  # (T*K,)
        scores_sorted = top_scores.view(-1)[token_indices_sorted]                     # (T*K,)
        if self.routed_scale != 1.0:
            scores_sorted = scores_sorted * self.routed_scale
        # The flat index enumerates (token 0 slot 0), (token 0 slot 1), (token 1 slot 0), ...
        # so integer-dividing by K recovers the original token id.
        token_ids = token_indices_sorted // self.top_k                                # (T*K,)
        routed_input = x_flat[token_ids]                                              # (T*K, D)

        # Shared expert: launched before the routed experts since it has no
        # data dependency on the routing — the kernels can overlap on the GPU
        shared_output = self.shared_expert(x_flat)

        # Expert MLPs on the expert-sorted rows, gated by their scores on the way out
        routed_output = self.experts(routed_input, num_tokens_per_expert)  # (T*K, D)
        self.observe(routed_output, num_tokens_per_expert)
        routed_output = routed_output * scores_sorted.unsqueeze(-1).to(routed_output.dtype)

        # Combine: un-permute the rows back to their original (token, slot)
        # positions in a zeros buffer, then sum the K contributions per token.
        # (Not index_add_: every destination here is written exactly once, so this
        # scatter + clean sum reduction beats atomics by ~9% compiled, see dev/moe_bench.py)
        combined = torch.zeros(B * S * self.top_k, D, dtype=routed_output.dtype, device=routed_output.device)
        combined[token_indices_sorted] = routed_output       # (T*K, D)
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
    variant, vargs = getattr(routers[0], "variant", ""), getattr(routers[0], "variant_args", {})
    old_biases = biases
    if rule == "sign":
        biases = biases + coeff * torch.sign(mean_counts - counters)
    elif rule == "proportional": # Step 4a option: step in proportion to the relative load error
        biases = biases + coeff * (mean_counts - counters) / mean_counts.clamp(min=1)
    else:
        raise ValueError(f"unknown balancing rule {rule}")
    if variant in ABS:  # larger steps in the more imbalanced layers
        imb = counters.max(dim=-1, keepdim=True).values / mean_counts.clamp(min=1)
        mult = imb.clamp(1.0, vargs.get("abs_cap", 3.0)).pow(vargs.get("abs_gamma", 1.0))
        biases = old_biases + (biases - old_biases) * mult
    if variant in LRB:
        routers[-1].v_lrb.fill_(vargs.get("lrb", 1.5))
    if variant in EBS:  # larger steps in the first and last MoE layers
        mult = torch.ones(len(routers), 1, device=biases.device)
        mult[0], mult[-1] = vargs.get("ebs_mult", 3.0), vargs.get("ebs_mult", 3.0)
        biases = old_biases + (biases - old_biases) * mult
    if variant in QB:  # quantile-balanced target bias from the last micro-batch's scores, in place of the step
        rows = []
        for i, r in enumerate(routers):
            s, b = r._v_qb_scores[::int(vargs.get("qb_stride", 8))], old_biases[i]  # every qb_stride-th token (T', E), (E,)
            sb = s + b
            top2 = sb.topk(2, dim=-1).values                                    # (T, 2)
            other = torch.where(sb >= top2[:, :1], top2[:, 1:2], top2[:, :1])   # max over the other experts
            k = max(1, int(round(r.top_k / r.num_experts * s.size(0))))        # the K/E quantile: e wins K/E of the tokens
            target = (other - s).kthvalue(k, dim=0).values                      # expert e wins iff b_e > other - s_e
            rows.append(b + vargs.get("qb_rate", 0.5) * (target - b))
        biases = torch.stack(rows)
    biases = biases - biases.mean(dim=-1, keepdim=True)  # center to prevent drift
    if variant in BDC:
        biases = biases * (1 - vargs.get("bdecay", 0.003))
    if variant in BCL:
        biases = biases.clamp(-vargs.get("bclamp", 0.1), vargs.get("bclamp", 0.1))
    for i, router in enumerate(routers):
        router.expert_bias.copy_(biases[i])
        router.tokens_per_expert_counter.zero_()
        if getattr(router, "variant", "") in RWD:  # decoupled weight decay on the gate, once per step
            router.gate.weight.mul_(1 - router.variant_args.get("rwd", 1e-3))
        if getattr(router, "variant", "") in REV:  # raise the gate-only bias of experts whose mean gate is low
            mean_gate = router.v_gsum / counters[i].clamp(min=1)
            low = (mean_gate < router.variant_args.get("rev_thr", 0.4)) & (counters[i] > 0)
            step = router.variant_args.get("rev_step", 0.01)
            router.v_gbias.copy_((router.v_gbias + torch.where(low, step, -step)).clamp(min=0))
            router.v_gsum.zero_()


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
