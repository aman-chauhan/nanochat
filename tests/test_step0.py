"""
Tests for the Step 0 options: --seed, --data-seed and --moe-last-n. Example run:

python -m pytest tests/test_step0.py -v
"""
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import nanochat.dataloader as dataloader
from nanochat.common import compute_init
from nanochat.gpt import GPT, GPTConfig, MLP
from nanochat.moe import MoE
from scripts.step0_check import parse_log


def build(seed=0, **kwargs):
    config = GPTConfig(sequence_len=32, vocab_size=64, n_layer=4, n_head=2, n_kv_head=2, n_embd=128, **kwargs)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    compute_init("cpu", seed=seed)
    model.init_weights()
    return model

MOE = dict(num_experts=8, top_k=1)

# -----------------------------------------------------------------------------
# --moe-last-n

@pytest.mark.parametrize("last_n,expected", [(-1, [1, 1, 1, 1]), (1, [0, 0, 0, 1]), (2, [0, 0, 1, 1]), (4, [1, 1, 1, 1])])
def test_moe_goes_in_the_last_n_layers(last_n, expected):
    model = build(moe_last_n=last_n, **MOE)
    assert [isinstance(b.mlp, MoE) for b in model.transformer.h] == [bool(e) for e in expected]
    assert len(model.moe_routers()) == sum(expected)

@pytest.mark.parametrize("spec,expected", [("1:3", [0, 1, 1, 0]), ("0:4", [1, 1, 1, 1]), ("3:4", [0, 0, 0, 1])])
def test_moe_layers_puts_moe_in_the_range(spec, expected):
    model = build(moe_layers=spec, **MOE)
    assert [isinstance(b.mlp, MoE) for b in model.transformer.h] == [bool(e) for e in expected]
    assert len(model.moe_routers()) == sum(expected)

def test_moe_layers_default_leaves_every_layer_as_before():
    # The default must build exactly today's models (M4 and the partial runs stay valid)
    for kwargs in (MOE, dict(moe_last_n=2, **MOE), dict(num_experts=0)):
        a, b = build(**kwargs), build(moe_layers="", **kwargs)
        assert [type(x.mlp) for x in a.transformer.h] == [type(x.mlp) for x in b.transformer.h]
        sa, sb = a.state_dict(), b.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)

def test_full_size_middle_8_matches_last_8():
    def meta(**kwargs):
        with torch.device("meta"):
            return GPT(GPTConfig(n_layer=16, n_head=8, n_kv_head=8, n_embd=1024, **kwargs))
    mid, last = meta(moe_layers="4:12", **MOE), meta(moe_last_n=8, **MOE)
    assert [b.mlp.__class__ for b in mid.transformer.h][4:12] == [MoE] * 8
    assert mid.estimate_flops() == last.estimate_flops()
    assert mid.num_scaling_params() == last.num_scaling_params()

def test_no_experts_means_dense_everywhere():
    assert all(isinstance(b.mlp, MLP) for b in build(num_experts=0, moe_last_n=2).transformer.h)

def test_full_size_partial_models_keep_compute_matched():
    def meta(**kwargs):
        with torch.device("meta"):
            return GPT(GPTConfig(n_layer=16, n_head=8, n_kv_head=8, n_embd=1024, **kwargs))
    dense, full = meta(), meta(**MOE)
    extra_full = full.num_scaling_params()["total"] - dense.num_scaling_params()["total"]
    for n in (4, 8):
        partial = meta(moe_last_n=n, **MOE)
        assert partial.estimate_flops() == pytest.approx(dense.estimate_flops(), rel=1e-3)
        assert partial.num_scaling_params()["total"] - dense.num_scaling_params()["total"] == extra_full * n // 16

@pytest.mark.parametrize("layers", [dict(moe_last_n=1), dict(moe_last_n=2), dict(moe_last_n=-1), dict(moe_layers="1:3")])
def test_every_parameter_trains(layers, monkeypatch):
    # A CPU test: use SDPA even when a GPU is visible (FA3 has no CPU kernel), and run the optimizer's compiled
    # steps eagerly (CPU compilation needs setuptools). Same math, so the test still checks what it did.
    import nanochat.flash_attention as fa
    monkeypatch.setattr(fa, "USE_FA3", False)
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    model = build(**layers, **MOE)
    optimizer = model.setup_optimizer()
    for group in optimizer.param_groups:
        group["lr"] *= 0.05 # no warmup here
    before = {k: v.clone() for k, v in model.named_parameters()}
    x = torch.randint(0, 64, (4, 32))
    first = None
    for _ in range(8):
        loss = model(x, x.roll(-1, 1))
        first = first if first is not None else loss.item()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        model.update_moe_balancing()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert loss.item() < first
    unchanged = [k for k, v in model.named_parameters() if torch.equal(v, before[k])]
    assert unchanged == []

# -----------------------------------------------------------------------------
# --seed

def test_seed_controls_init():
    a, b, c = build(seed=42), build(seed=42), build(seed=43)
    wte = lambda m: m.transformer.wte.weight
    assert torch.equal(wte(a), wte(b))
    assert not torch.equal(wte(a), wte(c))

def test_default_seed_is_still_42():
    compute_init("cpu")
    default = torch.rand(4)
    compute_init("cpu", seed=42)
    assert torch.equal(default, torch.rand(4))

# -----------------------------------------------------------------------------
# --data-seed

@pytest.fixture
def shards(tmp_path, monkeypatch):
    """10 training shards and 1 validation shard, 2 row groups each. Documents name their shard."""
    paths = []
    for i in range(11):
        path = str(tmp_path / f"shard_{i:05d}.parquet")
        pq.write_table(pa.table({"text": [f"{i}:{d}" for d in range(4)]}), path, row_group_size=2)
        paths.append(path)
    monkeypatch.setattr(dataloader, "list_parquet_files", lambda **kwargs: list(paths))

def read(split, n, data_seed=-1, resume=None):
    batches = dataloader._document_batches(split, resume, 128, data_seed)
    return [next(batches) for _ in range(n)]

def shard_order(*args, **kwargs):
    return [int(docs[0].split(":")[0]) for docs, _ in read(*args, **kwargs)][::2]

def test_default_order_is_unchanged(shards):
    assert shard_order("train", 20) == list(range(10))

def test_data_seed_reorders_training_shards_only(shards):
    one, again, two = (shard_order("train", 20, data_seed=s) for s in (1, 1, 2))
    assert one == again
    assert one != two and one != list(range(10))
    assert sorted(one) == sorted(two) == list(range(10)) # every shard once, never the validation shard

def test_validation_data_never_changes(shards):
    assert read("val", 4) == read("val", 4, data_seed=1) == read("val", 4, data_seed=2)
    assert set(shard_order("val", 4, data_seed=1)) == {10}

def test_resume_continues_in_the_shuffled_order(shards):
    full = read("train", 20, data_seed=1)
    pq_idx, rg_idx, epoch = full[6][1]
    rest = read("train", 13, data_seed=1, resume=dict(pq_idx=pq_idx, rg_idx=rg_idx, epoch=epoch))
    assert rest == full[7:]

# -----------------------------------------------------------------------------
# step0_check log parsing

def test_parse_log_skips_warmup_steps():
    lines = [f"step {i:05d}/00014 (0.00%) | loss: 1.0 | lrm: 1.00 | dt: {9999 if i <= 10 else 100 + i}.00ms | tok/sec: 1" for i in range(14)]
    log = "\n".join(lines + ["step 00000 | moe load imbalance: 0.9000", "step 00100 | moe load imbalance: 0.1500", "Peak memory usage: 2048.00MiB"])
    assert parse_log(log) == {"ms_per_step": 112.0, "peak_gib": 2.0, "load_imbalance": 0.15}
