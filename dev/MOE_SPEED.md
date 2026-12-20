# MoE speed work (branch `moe-speed`)

Separate from the small-scale MoE study: the study runs on its pinned code (`e451268`, branch `small-scale-moe`) and uses nothing from this branch. Everything here was measured on one H100 SXM at depth 16, top-1 of 8 routed experts plus a shared expert, batch 32 x 2048 tokens per micro-step.

## The problem

For the same compute, a MoE training step is slower than a dense one: 1.16x in BF16 and 1.24x with FP8 (study log, FP8 timing check). Every bit of that slowdown eats into MoE's learning advantage. The extra time goes mostly into moving tokens to their experts and back, the experts' matmuls, and converting weights between formats.

This branch tries to cut that overhead **without changing what the model computes**. The study's rule for speed changes (proposal, Section 9) is to reject any change that alters outputs beyond normal rounding.

## Status

| Change | What it does | H100 result | Rounding check | Verdict |
|---|---|---|---|---|
| Dispatch rewrite (`eb6deb7`) | Moves tokens to experts with an explicit permutation (gather in both directions) instead of indexing | 42 ms faster per step (2.0%); MoE/dense 1.160x to 1.137x | Pass | Worth keeping; upstream candidate |
| Fused combine (bench variant only) | Also fuses the recombine | 3.5 ms faster than the rewrite | Pass | Not worth a separate change |
| Weight cache (`327cf3e`, `fc5dd89`) | Converts each weight once per optimizer step instead of every micro-step | BF16: 0.3-0.6% for dense and MoE alike, so the slowdown doesn't move. FP8: MoE 1.2-1.3%, slowdown 1.215x to 1.205x | Pass; bit-identical with a compiled refresh | Too small alone; useful only inside an FP8-experts path |
| Bench (`scripts/moe_speed_bench.py`) | Step timing, per-component profile, bit-identity and rounding checks | Used for everything above | | Done |

## Results (H100, 2026-12-20)

**Full training step, median ms:**

| | ms | vs dense |
|---|---|---|
| Dense | 1787.1 | 1.000x |
| MoE, pinned code | 2073.6 | 1.160x |
| MoE, dispatch rewrite | 2031.7 | 1.137x |
| MoE, fused combine | 2028.2 | 1.135x |

Most of the saving is in sorting and recombining tokens: 83.9 ms per step with the pinned code, 45.9 with the rewrite, 29.5 fused.

**Weight cache, ms per step (change vs cache off):**

| | off | eager refresh | compiled refresh |
|---|---|---|---|
| Dense, BF16 | 1790.3 | 1784.6 (-5.7) | 1779.7 (-10.6) |
| MoE, BF16 | 2029.0 | 2017.2 (-11.8) | 2022.6 (-6.5) |
| Dense, FP8 | 1653.9 | 1647.2 (-6.7) | 1644.4 (-9.5) |
| MoE, FP8 | 2008.9 | 1985.6 (-23.3) | 1982.0 (-26.9) |

FP8 converts Linear layers as `base_train --fp8` does, so the routed experts stay BF16. That's why MoE gains so little from FP8: 0.9% against dense's 7.8% in the study's FP8 timing check.

**Rounding check** (`--part=rounding`). Training already runs compiled code, which rounds differently from eager code. That compiled-vs-eager difference (the *envelope*) is the rounding the study has accepted all along. A change passes if every output and gradient tensor stays within 1.25x the envelope, or within one bf16 rounding in norm and 2^-6 of the tensor's magnitude per element. The rule was fixed before any GPU result.
- **Dispatch rewrite:** only two tensors differ, the router weight's gradient (relative 3.5e-3, envelope 3.9e-3) and the input gradient (6.1e-4, envelope 7.7e-4). The earlier "max diff 4.0" was one bf16 step on router gradients of magnitude about 1,000. Compiled runs repeat exactly.
- **Weight cache:** bit-identical on BF16 layers. With an FP8 shared expert, an eager refresh differs slightly (at most 0.8% of elements; about 40x below the envelope), and a compiled refresh is bit-identical.
- **Cause of the FP8 difference:** torch.compile computed a different FP8 scale from eager code for 10 of 67 weights, with identical quantized bytes. Hence the rule: refresh the way the model runs. `base_train` refuses `--fp8` with `--cache-weights=eager`.

## How to run

```bash
python -m scripts.moe_speed_bench                        # dispatch rewrite: verify, layer and step timing, profile (~15 min)
python -m scripts.moe_speed_bench --part=weight-cache    # weight cache: verify, step timing in BF16 and FP8 (~45 min)
python -m scripts.moe_speed_bench --part=rounding        # is each difference normal rounding? (~10 min)
python -m scripts.moe_speed_bench --smoke --part=...     # tiny shapes on CPU, plumbing only
python -m pytest tests/test_moe_permute.py tests/test_weight_cache.py tests/test_moe_speed_bench.py
```

Results go to `run_records/moe_speed/`. The weight cache is opt-in: `base_train --cache-weights=compiled` (or `eager`, BF16 only).

## Open items

1. **FP8 routed experts.** This is the change that could alter Karpathy's verdict on MoE under FP8, and it's not started. It needs an FP8 grouped matmul for the experts. The weight cache removes only a small part of the cost: per MoE layer and micro-step, the activations to quantize (about 400M values) far outnumber the expert weights (about 67M). That's a rough count, not a measurement.
2. **Remaining overhead.** Sorting and recombining still cost 46 ms per step. The profile's "conversions and copies" bucket (372 ms per MoE step) hasn't been broken down.
3. **Weight cache on the H100 with `fc5dd89` defaults.** Optional: rerun `--part=weight-cache` (about 45 min) to confirm the compiled-refresh layer checks.
4. **Upstream pull request for the dispatch rewrite.** It would need porting onto upstream's current MoE code, then rerunning the bench and the rounding check.

## Commits

| Commit | Content |
|---|---|
| `eb6deb7` | Dispatch as an explicit permutation (`Permute`), tests, bench |
| `327cf3e` | Optional once-per-step weight cache, `--cache-weights`, tests, bench part `weight-cache` |
| `103d4a6` | Bench part `rounding` and its pass rule |
| `fc5dd89` | Refresh the way the model runs (FP8 needs compiled refresh); bench notes point to the rounding check |
