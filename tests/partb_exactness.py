"""Run by tests/test_moe_stack.py in a subprocess with NANOCHAT_DTYPE=bfloat16, so that on CPU the routed experts'
weights are cast (and so cached, and so fused_grad applies). Prints one line per mode."""
import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat import weight_cache

def build(**kw):
    torch.manual_seed(0)
    cfg = GPTConfig(sequence_len=32, vocab_size=256, n_layer=2, n_head=2, n_kv_head=2, n_embd=128, num_experts=4, top_k=1, moe_fast=True, **kw)
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu"); m.init_weights()
    return m

def train(m, compiled, fused=False, cache=False, steps=3, accum=3):
    if cache or fused:
        weight_cache.enable(m, fused_grad=fused)
        assert not fused or len(m._main_grads) == 4, getattr(m, '_main_grads', None) # 2 layers x (w_up, w_down)
    f = torch.compile(m, dynamic=False) if compiled else m
    opt = m.setup_optimizer()
    if cache or fused:
        weight_cache.refresh_after_each_step(opt, m)
    g = torch.Generator().manual_seed(1)
    losses = []
    for s in range(steps):
        for _ in range(accum):
            x, y = torch.randint(0, 256, (4, 32), generator=g), torch.randint(0, 256, (4, 32), generator=g)
            loss = f(x, y); (loss / accum).backward(); losses.append(loss.item())
        m.update_moe_balancing(1e-3); opt.step(); m.zero_grad(set_to_none=True)
    return losses, [p.detach().clone() for p in m.parameters()], [r.expert_bias.clone() for r in m.moe_routers()]

def same(a, b):
    return a[0] == b[0] and all(torch.equal(x, y) for x, y in zip(a[1], b[1])) and all(torch.equal(x, y) for x, y in zip(a[2], b[2]))

import sys
for compiled in [m == "compiled" for m in sys.argv[1:]] or (False, True):
    torch._dynamo.reset()
    ref = train(build(), compiled, cache=True)
    torch._dynamo.reset()
    cs = train(build(moe_count_sort=True), compiled, cache=True)
    torch._dynamo.reset()
    fg = train(build(), compiled, fused=True)
    print(f"compiled={compiled}: count_sort identical={same(ref, cs)}  fused_grad identical={same(ref, fg)}  loss {ref[0][-1]:.6f}")
