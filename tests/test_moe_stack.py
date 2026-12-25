"""
Step 4: the speed stack ported from scripts/moe_speed_bench.py (session C) into nanochat/moe.py behind moe_fast.

The bench's own stack (stack_forward + router_top1max, patched over the classes) is what session C checked on the
GPU: rounding, fp32 accuracy, determinism and timing. Here, on CPU, the port must give exactly the bench stack's
values and gradients, so those results carry over; and the port must agree with the default path up to rounding.
"""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.moe import MoE, TopKRouter


def tiny(**extra):
    torch.manual_seed(0)
    cfg = GPTConfig(sequence_len=32, vocab_size=256, n_layer=2, n_head=2, n_kv_head=2, n_embd=128, num_experts=4, top_k=1, **extra)
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu")
    m.init_weights()
    return m


def run(m, steps=1):
    g = torch.Generator().manual_seed(1)
    x, y = torch.randint(0, 256, (4, 32), generator=g), torch.randint(0, 256, (4, 32), generator=g)
    loss = m(x, y)
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}, [r.tokens_per_expert_counter.clone() for r in m.moe_routers()]


def test_port_equals_the_bench_stack(monkeypatch):
    import scripts.moe_speed_bench as bench
    forwards = MoE.forward, TopKRouter.forward
    monkeypatch.setattr(MoE, "forward", bench.stack_forward)
    monkeypatch.setattr(TopKRouter, "forward", bench.router_top1max)
    want = run(tiny())
    monkeypatch.setattr(MoE, "forward", forwards[0]) # not undo(): that would also undo conftest's setup
    monkeypatch.setattr(TopKRouter, "forward", forwards[1])
    got = run(tiny(moe_fast=True))
    assert torch.equal(got[0], want[0])
    assert got[1].keys() == want[1].keys() and all(torch.equal(got[1][k], want[1][k]) for k in want[1]), \
        [k for k in want[1] if not torch.equal(got[1][k], want[1][k])]
    assert all(torch.equal(a, b) for a, b in zip(got[2], want[2])) # same routing counts


def test_port_agrees_with_the_default_path():
    pin, fast = run(tiny()), run(tiny(moe_fast=True))
    assert all(torch.equal(a, b) for a, b in zip(pin[2], fast[2])) # same experts chosen (no ties in random scores)
    assert torch.allclose(pin[0], fast[0], rtol=1e-5, atol=1e-6)
    for k in pin[1]:
        assert torch.allclose(pin[1][k], fast[1][k], rtol=1e-4, atol=1e-6), k


def test_port_without_router_shared_is_the_default_path():
    # --moe-no-router-shared: top-1 by argmax and the fused combine only, which should round exactly as the pin
    # (eager, CPU; the GPU check is the bench's determinism part, candidate port-exact_cache-compiled)
    pin, fast = run(tiny()), run(tiny(moe_fast=True, moe_router_shared=False))
    assert all(torch.equal(a, b) for a, b in zip(pin[2], fast[2]))
    assert torch.equal(pin[0], fast[0])
    for k in pin[1]:
        assert torch.equal(pin[1][k], fast[1][k]), k


def test_port_keeps_the_tuning_settings_and_seams(monkeypatch):
    # routed_scale, the sequence balance loss and the seams act on the fast path as on the default path
    kw = dict(moe_routed_scale=2.0, moe_aux_coeff=1e-3, moe_router_logit_scale=0.5)
    pin, fast = run(tiny(**kw)), run(tiny(moe_fast=True, **kw))
    assert torch.allclose(pin[0], fast[0], rtol=1e-5, atol=1e-6)
    for k in pin[1]:
        assert torch.allclose(pin[1][k], fast[1][k], rtol=1e-4, atol=1e-6), k
    calls = []
    monkeypatch.setattr(MoE, "mix", lambda self, r, s: calls.append("mix") or r + s)
    monkeypatch.setattr(MoE, "observe", lambda self, o, n: calls.append("observe"))
    from nanochat.moe import SharedExpert
    monkeypatch.setattr(SharedExpert, "act", lambda self, h: calls.append("shared_act") or torch.relu(h).square())
    run(tiny(moe_fast=True))
    assert sorted(set(calls)) == ["mix", "observe", "shared_act"] and len(calls) == 6 # 2 MoE layers x 3 seams


def test_dense_run_refuses_moe_fast():
    import subprocess, sys
    r = subprocess.run([sys.executable, "-m", "scripts.base_train", "--depth=2", "--moe-fast", "--num-iterations=1"],
                       capture_output=True, text=True, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode != 0 and "moe_fast" in (r.stdout + r.stderr)


@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_part_b_ideas_are_bit_identical(mode):
    # Counting sort (--moe-count-sort) and fused cast-and-accumulate (--fused-grad): same losses, weights and
    # balancing biases as the port over 3 steps of 3 micro-steps. In bf16, so the expert casts are cached.
    import importlib.util, os, subprocess, sys
    if mode == "compiled" and importlib.util.find_spec("setuptools") is None:
        pytest.skip("CPU torch.compile needs setuptools")
    env = dict(os.environ, NANOCHAT_DTYPE="bfloat16", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.getcwd())
    if mode == "eager":
        env["TORCHDYNAMO_DISABLE"] = "1" # the optimizer's step is compiled too, which on CPU needs setuptools
    r = subprocess.run([sys.executable, "tests/partb_exactness.py", mode], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    line = [l for l in r.stdout.splitlines() if l.startswith("compiled=")][0]
    for name in ("count_sort", "fused_grad", "muon_stacked", "all_three", "dense_stacked"):
        assert f"{name} identical=True" in line, line
    # --moe-recompute-act: the same ops on the same values, so identical in eager mode. Compiled, the expert-sorted
    # input's recompute changes the order in which its input's three gradients (routed, shared, router) are summed:
    # one-ulp bf16 differences from step 2 on (the experts' output projections start at zero), so only the losses agree
    if mode == "eager":
        for name in ("recompute_act", "pin_recompute_act"):
            assert f"{name} identical=True" in line, line
    assert float(line.split("recompute_loss_diff=")[1].split()[0]) < 1e-3, line


def test_moe_diag_reads_fused_grad_buffers():
    # moe_diag reads gradient norms before the optimizer step, when fused_grad's buffers are not yet the weights' .grad
    from nanochat.moe_diag import _grad
    p = torch.nn.Parameter(torch.zeros(2))
    assert _grad(p) is None
    p._main_grad = torch.ones(2)
    assert _grad(p) is p._main_grad
    p.grad = torch.full((2,), 3.0)
    assert _grad(p) is p.grad


def _dist_train(device, stacked, steps=2, accum=2):
    from nanochat.optim import DistMuonAdamW
    m = tiny()
    m.to(device)
    opt = m.setup_optimizer()
    assert isinstance(opt, DistMuonAdamW)
    if stacked:
        opt.use_stacked_storage(m)
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        for _ in range(accum):
            x, y = torch.randint(0, 256, (4, 32), generator=g).to(device), torch.randint(0, 256, (4, 32), generator=g).to(device)
            (m(x, y) / accum).backward()
        opt.step()
        m.zero_grad(set_to_none=True)
        if stacked:
            opt.attach_stacked_grads()
    assert opt.stacked_misses == 0
    return [p.detach().cpu().clone() for p in m.parameters()]


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_dist_muon_stacked_storage_is_bit_identical(backend, monkeypatch):
    # DistMuonAdamW with one rank: the stacked path (reduce_scatter from the grad buffer, all_gather in place into the
    # params) gives exactly the default path's weights. gloo on CPU, nccl on a GPU.
    import socket
    import torch.distributed as dist
    if backend == "nccl" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    device = "cuda" if backend == "nccl" else "cpu"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for k, v in dict(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port)).items():
        monkeypatch.setenv(k, v)
    if device == "cuda":
        torch.cuda.set_device(0)
        # compile the GPU kernels in this process: the compiler's worker processes inherit conftest's
        # CUDA_VISIBLE_DEVICES="" and find no GPU
        monkeypatch.setattr(torch._inductor.config, "compile_threads", 1)
    # earlier tests in the same process (the speed bench's build_training) can exhaust the recompile limit of the
    # optimizer's compiled steps
    torch._dynamo.reset()
    dist.init_process_group(backend, rank=0, world_size=1)
    try:
        try:
            want = _dist_train(device, stacked=False)
        except RuntimeError as e:
            if backend == "gloo":
                pytest.skip(f"gloo lacks an op DistMuonAdamW uses: {str(e)[:120]}")
            raise
        got = _dist_train(device, stacked=True)
    finally:
        dist.destroy_process_group()
    assert all(torch.equal(a, b) for a, b in zip(want, got))
