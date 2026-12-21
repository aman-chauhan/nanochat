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
| Stack (sessions B and C, `bba54e2`, bench variant) | Rewrite + fused combine + top-1 by argmax + router rows merged into the shared expert's first matmul + compiled weight cache | Depth 16: 1,982.6 ms vs pinned 2,080.2 (4.7% faster); MoE/dense 1.163x to 1.108x. Depth 24 at 524,288 tokens: 1.222x (exact) to 1.164x | Pass (worst 1.052x the pinned code's fp32 error; same routes for all 524,288 tokens); fast path pass | Adoptable (rules C1, C2). Upstream candidate |
| FP8 routed experts (`697553d`, bench only) | `torch._scaled_grouped_mm` with row-wise scales, BF16 weight gradients | Expert block slower than BF16: 3.66 vs 3.52 ms (depth 16), 3.08 vs 2.55 ms (depth 24) | Accuracy within the Float8Linear bar | Not worth it without fused quantization kernels (rule C3 not met) |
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

## Where the MoE step's time goes (H100 traces, 2026-12-20)

`dev/moe_trace_breakdown.py` splits the bench's profiler traces by what each kernel does. GPU kernel time per optimizer step (8 micro-steps), MoE with the dispatch rewrite; idle gaps between kernels (about 80 ms) not included:

| Component | BF16 ms | FP8 ms | MoE only? |
|---|---|---|---|
| Routed expert matmuls (grouped) | 323 | 315 | Yes |
| Attention projections | 293 | 183 | |
| RMSNorm, with fused adds and gathers | 294 | 293 | |
| Shared expert matmuls | 282 | 155 | |
| Attention core (FA3) | 197 | 192 | |
| lm_head matmuls | 132 | 77 | |
| relu² activation | 112 | 194 | |
| Loss (softcap, log-softmax, NLL) | 78 | 86 | |
| Optimizer step | 54 | 54 | Partly: 4.5x the MLP parameters |
| Other fused elementwise | 30 | 222 | |
| Dispatch and combine (gathers, scatters) | 29 | 47 | Yes |
| Router matmuls (8 outputs) | 24 | 23 | Yes |
| Top-k | 19 | 18 | Yes |
| Expert weight casts, forward | 18 | 18 | Yes |
| Expert gradient accumulation | 15 | 15 | Yes |
| Sort and count | 11 | 11 | Yes |
| Other (embeddings, gates, casts, small) | 38 | 38 | |
| **Total kernel time** | **1948** | **1942** | |

What it shows:
- **The bench's "conversions and copies" bucket (372 ms) was mislabeled.** It counted any kernel with `_to_copy` in its name, and torch.compile names fused kernels after every op they contain. Most were RMSNorm, the loss and activations. Real dtype conversions are about 30 ms per step. Fixed in the bench.
- **Grouped matmuls are less efficient.** With top-1 routing, each token's routed expert does exactly the shared expert's FLOPs, yet the grouped kernels take 323 ms against 282 for the shared expert's ordinary GEMMs: 15% slower, about 41 ms. The largest single MoE inefficiency.
- **The small MoE-only pieces add up:** router matmuls 24, top-k 19, dispatch and combine 29, sort and count 11, expert weight casts 18, expert gradient accumulation 15. About 115 ms.
- **FP8 is a wash for MoE.** It saves about 299 ms of matmul time and adds about 300 ms of quantization work (activations and gradients, fused into neighboring kernels). Charging each quantization kernel to the matmul it feeds (a heuristic): the shared expert nets about +22 ms, attention projections about 0, lm_head about -13. Since a routed expert has the shared expert's shapes, FP8 routed experts could at best net about as much as the shared expert, roughly 1% of the step. Quantization work scales with tokens x (in + out) and matmul work with tokens x in x out, so FP8 pays more for wider layers: dense's 4096-wide MLP is why dense gains 7.8% from FP8. FP8 experts look more promising at larger widths than at depth 16.
- **No dense trace was saved** (the bench profiles MoE only), so the MoE-minus-dense split above is inferred from what only MoE runs, not measured.

Candidates with no custom kernels, each still to be measured and judged by the rounding check: top-1 by `max` instead of `topk` (up to about 15 ms; tie-breaking must match); computing the router's 8 outputs in the shared expert's first GEMM, which reads the same input (up to about 20 ms; changes rounding); the weight cache (about 12 ms); the fused combine (about 4 ms over the rewrite).

## How to run

```bash
python -m scripts.moe_speed_bench                         # dispatch rewrite: verify, layer and step timing, profile (~15 min)
python -m scripts.moe_speed_bench --part=weight-cache     # weight cache: verify, step timing in BF16 and FP8 (~45 min)
python -m scripts.moe_speed_bench --part=rounding         # rounding and fp32 accuracy checks, every candidate (~15 min)
python -m scripts.moe_speed_bench --part=determinism      # targeted determinism and the 50-step fast-path check (~45 min)
python -m scripts.moe_speed_bench --part=steps            # full steps for every candidate, 2 processes each (~40 min)
python -m scripts.moe_speed_bench --part=fp8-layers [--depth=24]   # FP8 cost per layer type (~30-40 min)
python -m scripts.moe_speed_bench --part=fp8-experts      # FP8 routed experts, d16 and d24 (~10-25 min)
python -m scripts.moe_speed_bench --part=stack-steps [--depth=24 --tokens-per-step=524288]   # all accepted changes together, FP8 scope (~35-50 min)
python -m scripts.moe_speed_bench --smoke --part=...      # tiny shapes on CPU, plumbing only
python dev/moe_trace_breakdown.py [--n-embd 1536] trace_dense.json.gz trace_exact.json.gz   # step split by kernel role
python -m pytest tests/test_moe_permute.py tests/test_weight_cache.py tests/test_moe_speed_bench.py tests/test_fp8_experts.py
```

Results go to `run_records/moe_speed/`. The weight cache is opt-in: `base_train --cache-weights=compiled` (or `eager`, BF16 only). FP8 routed experts (`nanochat/fp8_experts.py`) are bench-only. The plan for the next GPU session, and the rules its results are judged by, are in `dev/MOE_SPEED_PLAN.md`.

## Session C results (H100, 2026-12-21; $7.29)

| Depth 16, 524,288 tokens per step | ms per step | x dense | Peak GiB |
|---|---|---|---|
| Dense | 1,789.5 | | 47.1 |
| Pinned MoE | 2,080.2 | 1.163 | 57.4 |
| Exact | 2,039.4 | 1.140 | 57.2 |
| Stack | 1,982.6 | 1.108 | 57.4 |
| Dense, FP8 everywhere | 1,654.5 | | 47.9 |
| Stack, FP8 everywhere | 1,968.2 | 1.190 (vs dense FP8) | 65.5 |
| Stack, FP8 on the shared expert only | 1,960.0 | 1.185 (vs dense FP8) | 54.2 |

| Depth 24, 524,288 tokens per step (32 micro-steps of 8) | ms per step | x dense | Peak GiB |
|---|---|---|---|
| Dense | 5,180.3 | | 36.8 |
| Exact | 6,330.5 | 1.222 | 59.7 |
| Stack | 6,031.0 | 1.164 | 60.0 |
| Dense, FP8 everywhere | 4,537.7 | | 32.4 |
| Stack, FP8 everywhere | 5,664.0 | 1.248 (vs dense FP8) | 60.6 |
| Stack, FP8 on the shared expert only | 5,825.0 | 1.284 (vs dense FP8) | 58.0 |

At micro-batch 16, depth-24 dense fits (58.8 GiB, 3.1% faster) but the stack runs out of memory, so MoE stays at micro-batch 8.

- **FP8 helps MoE much less than dense.** It saves dense 7.5% (depth 16) and 12.4% (depth 24), but the stack only 0.7-1.1% and 6.1%, because the routed experts stay BF16. So FP8 widens MoE's slowdown: 1.108x to 1.19x at depth 16, 1.164x to 1.25x at depth 24. Scope: at depth 16 the shared expert only wins by 8.3 ms (4.6 ms beyond the spread; session B's single-process 36 ms `lm_head` cost did not reproduce at that size), at depth 24 FP8 everywhere wins by 161 ms.
- **Where MoE's extra time goes at depth 24** (stack vs dense, kernel time plus idle gaps, about 886 ms per step; `dev/moe_trace_breakdown.py` with the merged router matmul now counted as shared expert):

  | Cause | ms per step | Share |
  |---|---|---|
  | Gradient bookkeeping and optimizer: expert gradient accumulation +223, its bf16-to-fp32 casts +102, optimizer +158, other accumulation -27 | +457 | 52% |
  | Matmuls (routed + shared + attention, against dense MLP + attention) | +204 | 23% |
  | RMSNorm kernels with fused gathers | +107 | 12% |
  | Routing (sort and count, dispatch and combine) | +97 | 11% |
  | Idle gaps inside phases | +81 | 9% |
  | Everything else | -59 | -7% |

  At depth 16 the same split is about +60 bookkeeping, +62 matmuls, +24 routing. The bookkeeping grows with expert parameters times micro-steps: depth 24 has about 3.4x the expert parameters and, at micro-batch 8, 4x the micro-steps. Every micro-step, each expert weight gradient is converted from bf16 to fp32 (`triton_poi_fused__to_copy`) and then added into the fp32 gradient (`aten::add_`): two passes over 8x the MLP weights.

## Open items

0. **Gradient bookkeeping (session C finding, the largest remaining cost at depth 24).** Candidates without custom kernels: let `torch.compile` see the gradient accumulation (compiled autograd), so the cast fuses into the add and one of the two passes goes (about 100 ms at depth 24, plus about 40 ms for dense); fewer micro-steps, which needs memory (the stack doesn't fit at micro-batch 16); and the optimizer's +158 ms per step for the experts. Untested.

1. **FP8 routed experts.** Measured in session B: slower than BF16 at both depths (see Status). Before that, the traces argued against it at depth 16: FP8 already nets about zero for MoE, and routed experts have the shared expert's shapes, which net only about 1% of the step. Worth revisiting at larger widths. The weight cache doesn't change this: weights are about a tenth of the quantization work.
2. **Remaining overhead.** See "Where the MoE step's time goes": grouped-matmul inefficiency (about 41 ms) and about 115 ms of small MoE-only kernels. A dense trace (5-10 min of GPU) would turn the inferred MoE-minus-dense split into a measured one.
3. **Weight cache on the H100 with `fc5dd89` defaults.** Optional: rerun `--part=weight-cache` (about 45 min) to confirm the compiled-refresh layer checks.
4. **Upstream pull request for the dispatch rewrite.** It would need porting onto upstream's current MoE code, then rerunning the bench and the rounding check.

## Commits

| Commit | Content |
|---|---|
| `eb6deb7` | Dispatch as an explicit permutation (`Permute`), tests, bench |
| `327cf3e` | Optional once-per-step weight cache, `--cache-weights`, tests, bench part `weight-cache` |
| `103d4a6` | Bench part `rounding` and its pass rule |
| `fc5dd89` | Refresh the way the model runs (FP8 needs compiled refresh); bench notes point to the rounding check |
| `bfeaa6d` | `dev/moe_trace_breakdown.py`, the step-time breakdown above, and the bench's "conversions and copies" bucket fixed |
