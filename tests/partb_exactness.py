"""Run by tests/test_moe_stack.py in a subprocess with NANOCHAT_DTYPE=bfloat16, so that on CPU the routed experts'
weights are cast (and so cached, and so fused_grad applies). Prints one line per mode."""
import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat import weight_cache
import nanochat.moe as moe_module

def build(dense=False, **kw):
    torch.manual_seed(0)
    moe = {} if dense else dict(num_experts=4, top_k=1, moe_fast=True)
    cfg = GPTConfig(sequence_len=32, vocab_size=256, n_layer=2, n_head=2, n_kv_head=2, n_embd=128, **moe, **kw)
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu"); m.init_weights()
    return m

def train(m, compiled, fused=False, cache=False, stacked=False, steps=3, accum=3, recompute=False):
    moe_module.RECOMPUTE_ACT = recompute
    if cache or fused:
        weight_cache.enable(m, fused_grad=fused)
        assert not fused or len(m._main_grads) == 4, getattr(m, '_main_grads', None) # 2 layers x (w_up, w_down)
    f = torch.compile(m, dynamic=False) if compiled else m
    opt = m.setup_optimizer()
    if cache or fused:
        weight_cache.refresh_after_each_step(opt, m)
    if stacked:
        opt.use_stacked_storage(m)
        for params, S, G in opt._stacked.values(): # the params really are views of the stacked tensor
            assert all(p.untyped_storage().data_ptr() == S.untyped_storage().data_ptr() for p in params)
    g = torch.Generator().manual_seed(1)
    losses = []
    for s in range(steps):
        for _ in range(accum):
            x, y = torch.randint(0, 256, (4, 32), generator=g), torch.randint(0, 256, (4, 32), generator=g)
            loss = f(x, y); (loss / accum).backward(); losses.append(loss.item())
        m.update_moe_balancing(1e-3); opt.step(); m.zero_grad(set_to_none=True)
        if stacked:
            opt.attach_stacked_grads()
            assert opt.stacked_misses == 0, "a gradient left its stacked buffer"
    return losses, [p.detach().clone() for p in m.parameters()], [r.expert_bias.clone() for r in m.moe_routers()], \
        [v.clone() for st in opt.state.values() for v in st.values() if torch.is_tensor(v)]

def same(a, b): # losses, weights, balancing biases and optimizer state
    return a[0] == b[0] and all(len(a[i]) == len(b[i]) and all(torch.equal(x, y) for x, y in zip(a[i], b[i])) for i in (1, 2, 3))

import sys
for compiled in [m == "compiled" for m in sys.argv[1:]] or (False, True):
    torch._dynamo.reset()
    ref = train(build(), compiled, cache=True)
    torch._dynamo.reset()
    cs = train(build(moe_count_sort=True), compiled, cache=True)
    torch._dynamo.reset()
    fg = train(build(), compiled, fused=True)
    torch._dynamo.reset()
    stk = train(build(), compiled, cache=True, stacked=True)
    torch._dynamo.reset()
    all3 = train(build(moe_count_sort=True), compiled, fused=True, stacked=True)
    torch._dynamo.reset()
    pin = train(build(moe_count_sort=True), compiled, fused=True)
    torch._dynamo.reset()
    pin_ract = train(build(moe_count_sort=True), compiled, fused=True, recompute=True)
    torch._dynamo.reset()
    ract = train(build(), compiled, cache=True, recompute=True)
    torch._dynamo.reset()
    dref = train(build(dense=True), compiled)
    torch._dynamo.reset()
    dstk = train(build(dense=True), compiled, stacked=True)
    print(f"compiled={compiled}: count_sort identical={same(ref, cs)}  fused_grad identical={same(ref, fg)}  "
          f"muon_stacked identical={same(ref, stk)}  all_three identical={same(ref, all3)}  "
          f"dense_stacked identical={same(dref, dstk)}  recompute_act identical={same(ref, ract)}  "
          f"pin_recompute_act identical={same(pin, pin_ract)}  "
          f"recompute_loss_diff={max(abs(x - y) for x, y in zip(ref[0] + pin[0], ract[0] + pin_ract[0])):.2e}  loss {ref[0][-1]:.6f}")
