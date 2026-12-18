"""
The permutation-based dispatch and combine in MoE.forward must give bit-identical values
and gradients to the indexing + scatter-into-zeros version it replaced. Example run:

python -m pytest tests/test_moe_permute.py -v
"""
import importlib.util

import pytest
import torch

from nanochat.common import compute_init
from nanochat.gpt import GPT, GPTConfig
from nanochat.moe import MoE, Permute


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


HAS_CPU_INDUCTOR = importlib.util.find_spec("setuptools") is not None


def layer(top_k, seed=0, experts=8, dim=128):
    config = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=dim, num_experts=experts, top_k=top_k)
    torch.manual_seed(seed)
    moe = MoE(config)
    for p in moe.parameters():
        torch.nn.init.normal_(p, std=0.05)
    moe.router.expert_bias.normal_(std=0.02) # a trained-looking bias, so selection isn't just the raw scores
    return moe


def run(moe, forward, x, grad_out):
    x = x.clone().requires_grad_(True)
    moe.zero_grad(set_to_none=True)
    out = forward(moe, x)
    out.backward(grad_out)
    return out.detach(), x.grad, {n: p.grad.clone() for n, p in moe.named_parameters()}


def assert_identical(a, b):
    out_a, gx_a, g_a = a
    out_b, gx_b, g_b = b
    assert torch.equal(out_a, out_b), (out_a - out_b).abs().max()
    assert torch.equal(gx_a, gx_b), (gx_a - gx_b).abs().max()
    assert g_a.keys() == g_b.keys()
    for name in g_a:
        assert torch.equal(g_a[name], g_b[name]), (name, (g_a[name] - g_b[name]).abs().max())


# -----------------------------------------------------------------------------
# Permute on its own

def test_permute_values_and_gradient():
    x = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    perm = torch.randperm(7)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(7)
    assert torch.equal(Permute.apply(x, perm, inv), x[perm])
    assert torch.autograd.gradcheck(lambda t: Permute.apply(t, perm, inv), (x,))


# -----------------------------------------------------------------------------
# One MoE layer: new forward vs reference, eager

@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_layer_bit_identical(top_k, dtype):
    moe = layer(top_k)
    x = torch.randn(4, 64, 128).to(dtype)
    grad_out = torch.randn(4, 64, 128).to(dtype)
    assert_identical(run(moe, MoE.forward, x, grad_out), run(moe, reference_forward, x, grad_out))


def test_layer_top_k_3_close():
    # With 3+ slots per token, the order of the K-way gradient sum may differ: equal up to rounding
    moe = layer(3)
    x, grad_out = torch.randn(4, 64, 128), torch.randn(4, 64, 128)
    (out_a, gx_a, g_a), (out_b, gx_b, g_b) = run(moe, MoE.forward, x, grad_out), run(moe, reference_forward, x, grad_out)
    assert torch.equal(out_a, out_b)
    torch.testing.assert_close(gx_a, gx_b)
    for name in g_a:
        torch.testing.assert_close(g_a[name], g_b[name])


def test_layer_with_an_expert_that_gets_no_tokens():
    moe = layer(1)
    moe.router.expert_bias[3] = -10.0
    x, grad_out = torch.randn(4, 64, 128), torch.randn(4, 64, 128)
    a = run(moe, MoE.forward, x, grad_out)
    assert_identical(a, run(moe, reference_forward, x, grad_out))
    assert a[2]["experts.w_up"][3].abs().sum() == 0


@pytest.mark.skipif(not HAS_CPU_INDUCTOR, reason="CPU torch.compile needs setuptools")
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_layer_bit_identical_compiled(top_k, dtype):
    # bf16 matters here: the compiler may keep fused intermediates in fp32, which
    # changes rounding unless the graph forces the same materialization points
    torch._dynamo.reset()
    moe = layer(top_k)
    x, grad_out = torch.randn(4, 64, 128).to(dtype), torch.randn(4, 64, 128).to(dtype)
    new = torch.compile(lambda m, t: MoE.forward(m, t), dynamic=False)
    ref = torch.compile(lambda m, t: reference_forward(m, t), dynamic=False)
    assert_identical(run(moe, new, x, grad_out), run(moe, ref, x, grad_out))


# -----------------------------------------------------------------------------
# Whole model: several optimizer steps, with load balancing

def train(forward, compiled, steps=6, top_k=1, moe_last_n=-1):
    torch._dynamo.reset()
    original = MoE.forward
    MoE.forward = forward
    try:
        config = GPTConfig(sequence_len=32, vocab_size=64, n_layer=3, n_head=2, n_kv_head=2, n_embd=128,
                           num_experts=8, top_k=top_k, moe_last_n=moe_last_n)
        with torch.device("meta"):
            model = GPT(config)
        model.to_empty(device="cpu")
        compute_init("cpu", seed=0)
        model.init_weights()
        optimizer = model.setup_optimizer()
        for group in optimizer.param_groups:
            group["lr"] *= 0.05
        step_fn = torch.compile(model, dynamic=False) if compiled else model
        g = torch.Generator().manual_seed(0)
        losses = []
        for _ in range(steps):
            x = torch.randint(0, 64, (4, 32), generator=g)
            loss = step_fn(x, x.roll(-1, 1))
            loss.backward()
            model.update_moe_balancing()
            optimizer.step()
            model.zero_grad(set_to_none=True)
            losses.append(loss.item())
        return losses, {k: v.clone() for k, v in model.state_dict().items()}
    finally:
        MoE.forward = original


@pytest.mark.parametrize("top_k,moe_last_n", [(1, -1), (2, -1), (1, 2)])
def test_training_bit_identical_eager(top_k, moe_last_n):
    with torch.compiler.set_stance("force_eager"):
        a = train(MoE.forward, compiled=False, top_k=top_k, moe_last_n=moe_last_n)
        b = train(reference_forward, compiled=False, top_k=top_k, moe_last_n=moe_last_n)
    assert a[0] == b[0]
    assert a[1].keys() == b[1].keys()
    for k in a[1]:
        assert torch.equal(a[1][k], b[1][k]), k


@pytest.mark.skipif(not HAS_CPU_INDUCTOR, reason="CPU torch.compile needs setuptools")
def test_training_bit_identical_compiled():
    a = train(MoE.forward, compiled=True)
    b = train(reference_forward, compiled=True)
    assert a[0] == b[0]
    for k in a[1]:
        assert torch.equal(a[1][k], b[1][k]), k
