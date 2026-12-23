"""Shared test setup. The tests are CPU tests; with a GPU visible they must still be the same tests.

- In-process CPU models use SDPA: Flash Attention 3 loads when a GPU is visible but has no CPU kernel.
- The MoE classes' forward methods, the compiler settings, deterministic mode and matmul precision are restored after
  each test: the speed bench's use() and build_training change them for the whole process.
- Subprocesses (the speed bench's depth-2 workers, the exactness script) get no GPU: depth 2 is a CPU plumbing
  depth, and FA3 cannot trace its tiny head shape (1 head of 128).
Tests that need the GPU on purpose (the nccl optimizer test) use it in-process, which this does not affect.
"""
import pytest
import torch

# Initialize CUDA now, while the GPU is visible: the fixture below hides it from subprocesses by setting
# CUDA_VISIBLE_DEVICES, which would also hide it from this process if CUDA were first touched after that.
if torch.cuda.is_available():
    torch.cuda.init()


def _precision_settings():
    out = {}
    for path in ("", "mkldnn", "mkldnn.matmul", "mkldnn.conv", "mkldnn.rnn", "cuda.matmul", "cudnn", "cudnn.conv", "cudnn.rnn"):
        obj = torch.backends
        for part in filter(None, path.split(".")):
            obj = getattr(obj, part)
        out[path] = obj
    return out


@pytest.fixture(autouse=True)
def cpu_test_setup(monkeypatch):
    import nanochat.flash_attention as fa
    from nanochat.moe import MoE, TopKRouter, ExpertGroup
    monkeypatch.setattr(fa, "USE_FA3", False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # The speed bench's use() installs its variants by assigning these methods; restore them after every test, so
    # a later test in the same process (the golden runs) sees the code as it is.
    saved = [(cls, cls.__dict__["forward"]) for cls in (MoE, TopKRouter, ExpertGroup)]
    # Process-wide settings that the bench's build_training (called in-process by some tests) changes: a golden run
    # after it would compile and round differently.
    for name in ("capture_scalar_outputs", "recompile_limit"):
        monkeypatch.setattr(torch._dynamo.config, name, getattr(torch._dynamo.config, name))
    det = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.get_float32_matmul_precision(), {k: o.fp32_precision for k, o in _precision_settings().items()}
    yield
    for cls, forward in saved:
        cls.forward = forward
    torch.use_deterministic_algorithms(det[0], warn_only=det[1])
    # set_float32_matmul_precision also rewrites the per-backend settings (CPU matmul "none" -> "ieee", which rounds
    # differently), even to its current value: put the legacy value back, then each backend's own
    torch.set_float32_matmul_precision(precision[0])
    for k, o in _precision_settings().items():
        o.fp32_precision = precision[1][k]
