# MoE Study Log

Working log for a study of when a Mixture of Experts model pays off in wall-clock training time at small scale: depth 16 on one H100, built on upstream's `moe3` branch. Newest entries first.

## Status

| | |
|---|---|
| Current step | M4b (M4 with seed 1) running since 04:28 UTC, 2026-12-20. Next: expert check on M4b, then LTb. Step 3 waits for the user's go |
| Code commit | `e451268` (frozen when D1 starts) |
| Approved | Steps 0-2 plus D1T, cap $265 (done). Repeats M4b and LTb plus M4b's expert check, about $74; stop and ask if heading past $80. Rounding check, $2 (speed study) |
| GPU-hours used | ~49.0 for Steps 0-2 (about $215 of the $265 cap), plus 0.98 for the speed bench ($4.30 of its $8). Run time only, idle pod time not included |

## Setup

| | |
|---|---|
| Code | `moe3` (`3a76bb9`) + tokenizer fix (`f7e6255`, from upstream `2ce972a`) + Step 0 options (`b484558`) + GPU profile (`e451268`) |
| Branch | `small-scale-moe` on `aman-chauhan/nanochat` |
| Hardware | RunPod, 1x H100 SXM |
| Rate | $4.39 per hour |
| Image | PyTorch 2.9.1, CUDA 12.8.1, Ubuntu 24.04 |
| Python | `uv sync --extra gpu`: torch 2.9.1+cu128 |
| Storage | Network volume at `/workspace` (~350 GB): home directory, repo, data and checkpoints |
| Data | 300 ClimbMix shards, all downloaded before any training |
| Weights & Biases | Not used: set `WANDB_MODE=disabled` before every training command |

## Results

**Step 0: GPU checks**

| Model | ms per step | Slowdown | Peak memory (GiB) | Expert imbalance |
|---|---|---|---|---|
| Dense, depth 16 | 1798 | 1.00 | 47.1 | n/a |
| MoE, all 16 layers | 2080 | 1.16 | 57.4 | 0.058 |
| MoE, last 4 layers | 1873 | 1.04 | 49.7 | 0.192 |
| MoE, last 8 layers | 1950 | 1.08 | 52.3 | 0.218 |
| Larger dense, depth 20 | 6501 | n/a | 40.7 | n/a |

**Training runs**

| Run | Steps | Training time (h) | Final `val_bpb` | GPU-hours | Notes |
|---|---|---|---|---|---|
| D1 | 3,584 | 1.77 | 0.799244 | 1.89 | 1 epoch, no resume, no crash. Peak 47.1 GiB. FA3 on. |
| M1 | 3,584 | 2.04 | 0.784864 | 2.17 | 1 epoch, no resume, no crash. Peak 57.4 GiB. Last expert imbalance 0.050 (step 3,500). FA3 on. |
| D2 | 7,168 | 3.53 | 0.773089 | 3.72 | 1 epoch, no resume, no crash. Peak 47.1 GiB. FA3 on. Checkpoints 2,000/4,000/6,000 deleted, final kept. |
| M2 | 7,168 | 4.07 | 0.755992 | 4.3 | 1 epoch, no resume, no crash. Peak 57.4 GiB. Last expert imbalance 0.053 (step 7,100). FA3 on. Checkpoints 2,000/4,000/6,000 deleted, final kept. |
| D1T (added after seeing M1, not in the original plan) | 4,128 | 2.03 | 0.793049 | 2.17 | 1 epoch, no resume, no crash. Peak 47.1 GiB. FA3 on. Checkpoints 2,000/4,000 deleted, final kept. |
| D1b | 3,584 | 1.77 | 0.798469 | 1.88 | Seed 1, data seed 1. 1 epoch, no resume, no crash. Peak 47.1 GiB. FA3 on. Checkpoint 2,000 deleted, final kept. |
| M1b | 3,584 | 2.05 | 0.785239 | 2.18 | Seed 1, data seed 1. 1 epoch, no resume, no crash. Peak 57.4 GiB. Last expert imbalance 0.062 (step 3,500). FA3 on. Checkpoint 2,000 deleted, final kept. |
| M4 | 14,336 | 8.20 | 0.735353 | 8.58 | 1 epoch, no resume, no crash. Peak 57.4 GiB. Last expert imbalance 0.064 (step 14,300). FA3 on. Checkpoints 2,000 to 14,000 deleted, final kept. |
| DT | 16,651 | 8.17 | 0.751209 | 8.53 | 1 epoch, no resume, no crash. Peak 47.1 GiB. FA3 on. Checkpoints 2,000 to 16,000 deleted, final kept. |
| LT | 4,550 | 8.05 | 0.741725 | 8.26 | Dense, depth 20, batch 1,048,576. 1 epoch, no resume, no crash. Peak 40.7 GiB. FA3 on. Checkpoints 2,000/4,000 deleted, final kept. |

**Comparisons** (margin = dense `val_bpb` - MoE `val_bpb`, so positive means MoE is better; "clearly better" needs at least 0.002, or more if the repeat pair raises it)

| Comparison | Margin | Verdict |
|---|---|---|
| M1 vs D1, equal tokens | 0.0144 | Clearly better at 1x (margin is above 0.002). Only the 1x result; the decision rule uses 2x. |
| M2 vs D2, equal tokens | 0.0171 | Clearly better at 2x (margin 0.0171, above 0.002). MoE is better at both 1x and 2x. |
| M1 vs D1T, equal time | 0.0082 | Clearly better at M1's training time (margin is above 0.002). Added after seeing M1. The threshold may rise after D1b and M1b. |
| M1b vs D1b, equal tokens | 0.0132 | Clearly better at 1x. Average with M1 vs D1: 0.0138. |
| M4 vs DT, equal time | 0.0159 | Clearly better at M4's training time (margin is above 0.002). The primary comparison. |
| M4 vs LT, equal time | 0.0064 | Clearly better at M4's training time (margin is above 0.002). LT trained 1.8% less time than M4. |

## Open items

- [x] Download 300 shards and retrain the tokenizer
- [x] Rerun `scripts/step0_check.py` with Flash Attention 3 and fill the Step 0 table
- [x] Write and run the GPU profile (measurement only)
- [x] Re-cost Steps 1-2 from measured step times and the pod rate
- [x] User's go-ahead for Step 1
- [x] Freeze the code commit before D1 (`e451268`)
- [ ] Fix `test_every_parameter_trains` on GPU machines (after Step 2)
- [ ] Exact resume: save the packing buffer in checkpoints (after the study)

---

## 2026-12-18: Validity audit before M1

No bug found that invalidates D1 or blocks M1. No code change. Scripts and output in `run_records/audit`.

Checked and clean:

- Split: the validation shard is never trained on, by the models or the tokenizer. `token_bytes` is correct for all 32,768 tokens.
- Validation set: the same rows for every run, including LT at batch 16 (compared the first 640 rows), with no wrap-around.
- Data loader: GPU copies are synchronous, so reused buffers cannot be overwritten early.
- GPU expert path: matches a per-token reference exactly in the forward pass, with balanced and skewed routing. Compiled gradients differ by at most 0.2% (bf16 rounding).
- Causality: changing later tokens leaves earlier logits unchanged, for D1's checkpoint and a random-weight MoE.
- D1 step time is steady: 1,780 ms mean, no step above 1,900 ms.

Known limits:

- **Duplicate documents.** Share of validation characters in documents that also appear whole in training: 0.05% at 1x, 0.09% at 2x, 0.16% at 4x, 0.18% for DT. Small, but it grows with run length. If M4 vs DT or LT is close, rescore without those documents.
- **Upstream tuning.** The MoE settings were swept upstream at depth 16, so they may be better tuned for this size than the dense ones. Disclose.
- **Host changes.** Run lengths for DT and LT depend on step time. If the pod moves to another machine, re-measure dense and MoE step times first.
- **Noise.** One repeat pair gives one sample of the noise, so a margin just above 0.002 is weak evidence.

## 2026-12-20: Rounding check (speed study) done, M4b started

- Rounding check: `moe-speed` at `103d4a6`, `--part=rounding`, 04:27:15 to 04:28:01 UTC (46 s, about $0.06 of $2), exit 0. **Every change passes as normal rounding**: the dispatch rewrite (exact and fused), and the weight cache (eager and compiled refresh) on a BF16 MoE layer, a MoE layer with an FP8 shared expert and an FP8 linear layer. The current code compiled twice is identical in every case. Back on `small-scale-moe`, pin check clean.
- M4b started 04:28 UTC, 14,336 steps. Pin clean, GPU idle, FA3 on. Step-0 `val_bpb` 3.171513, exactly equal to M1b's.
- Data: the shuffled order has room for both runs within one epoch. By file size, M4b needs about as many shards as M4 (169 of 300) and LTb as LT (107 of 300).

## 2026-12-20: Repeats of M4 and LT approved, decision rule fixed

Recorded 04:27 UTC, 2026-12-20, before either run started.

- The user approved repeating M4 and LT with seed 1 on this pod, on the pinned code (`e451268`), one GPU, about $74. Stop and ask if heading past $80.
- M4b: M4's command plus `--seed=1 --data-seed=1`, 14,336 steps. LTb: LT's command plus the same flags, 4,550 steps. Step counts stay as they are, whatever the new step times.
- M4b's step-0 `val_bpb` must equal M1b's 3.171513 exactly; if not, stop. Expert check on M4b; stop only on a FAIL. No CORE for the repeats.

**Decision rule**

- M4 vs LT: average the two margins, (LT - M4) and (LTb - M4b). An average of 0.002 or more: "M4 beats LT" stands. Below 0.002: a tie under Section 7, and the action becomes "Beats DT but not LT: pause for a fresh decision".
- M4b vs DT is an extra comparison only. DT has no repeat, so its verdict stays as it is.
- Noise at 4x: report how far each model moved between seeds, and how far the M4-LT margin moved. If the margin moved by more than 0.002, flag it to the user before anything else.
- Time match: report LTb's training time against M4b's; flag a difference above 5%.

## 2026-12-20: Speed study: MoE speed bench (separate from the study results)

Branch `moe-speed` at `327cf3e`, both parts, default flags. 02:36 to 03:35 UTC, 0.98 h, about $4.30. Exit 0. Afterwards back on `small-scale-moe`, pin check clean. No study result changes. Output: `run_records/logs/speed_bench.log`, `run_records/moe_speed`.

**Both parts ended with a WARNING: not bit-identical on this machine, do not adopt.** Under the Section 9 rule, neither change can be used as it stands.

| Bit-identity, one layer | Identical | Max difference |
|---|---|---|
| Dispatch rewrite (exact), eager | Yes | 0 |
| Dispatch rewrite (exact), compiled | **No** | 4.0 |
| Weight cache, MoE BF16, compiled | Yes | 0 |
| Weight cache, MoE with FP8 shared expert, compiled | **No** | 4.0 |
| Weight cache, one FP8 linear layer, compiled | Yes | 0 |

- Three-step training runs cannot settle it: the control (same code twice) also gives different weights. Loss differences were 0 for the dispatch rewrite and at most 2.9e-06 for the cache (control 0 and 9.5e-07).
- Cause not known. The compiled layer checks have no same-code control, and the maximum is absolute, with no scale or tensor name.

| Step time, median ms | Dense | MoE | Slowdown |
|---|---|---|---|
| Current code, BF16 | 1787.1 | 2073.6 | 1.160x |
| Dispatch rewrite (exact), BF16 | 1787.1 | 2031.7 | 1.137x |
| Dispatch rewrite (fused), BF16 | 1787.1 | 2028.2 | 1.135x |
| Exact, BF16, second run | 1790.3 | 2029.0 | 1.133x |
| Exact + cache (eager), BF16 | 1784.6 | 2017.2 | 1.130x |
| Exact + cache (compiled), BF16 | 1779.7 | 2022.6 | 1.136x |
| Exact, FP8 | 1653.9 | 2008.9 | 1.215x |
| Exact + cache (eager), FP8 | 1647.2 | 1985.6 | 1.206x |
| Exact + cache (compiled), FP8 | 1644.4 | 1982.0 | 1.205x |

- The dispatch rewrite saves about 42 ms per step (2.0%), above the expected 20 ms. Sorting and recombining fell from 83.9 to 45.9 ms.
- The cache saves 6-12 ms in BF16 and 23-27 ms on MoE in FP8. It speeds up dense by 6-11 ms too, so the BF16 slowdown barely moves.

## 2026-12-20: Step 2 gate

**Evidence**

| Comparison at M4's training time | Margin | Verdict |
|---|---|---|
| M4 vs DT (dense, depth 16) | 0.0159 | Clearly better |
| M4 vs LT (dense, depth 20) | 0.0064 | Clearly better |

- Threshold 0.002, set before training and confirmed by the repeat pair. Neither margin is too close to call, so no repeat is required.
- **Section 7: M4 beats both DT and LT, so the action is "Go to Step 3".** This also meets the proposal's definition of "MoE works" at depth 16, provisional until Step 4.
- G > 1.16x at this length (the token ratio DT / M4).

**Limits**

- One pair per comparison at this length. The only noise estimate is at 1x.
- LT trained 1.8% less time than M4, DT 0.35% less.
- M4 had three slow steps (6,048, 6,056 and 6,071: 6.3, 12.8 and 12.0 s against a median of 2.05 s), cause unknown. They added about 25 s (0.09%) to its training time. DT and LT were sized from that total, so they got slightly more time, not less.
- Weight decay is not adjusted for run length (Section 11). This could favor LT over M4, and M4 slightly over DT.
- All learning results are BF16. With `--fp8` the slowdown is larger (next entry), and no FP8 model was trained to length.
- The MoE settings were swept upstream at depth 16; LT is not proven to be the best dense model for this time.
- Expert check on M4: 0 FAIL, 5 WARN.

**Next, only after the user's decision:** the MoE speed bench, then a separate go for Step 3.

## 2026-12-20: FP8 timing check done

Speed only; no learning comparison. Depth 16, 100 steps each, median over steps after 10, the same method as Step 0. 02:22 to 02:32 UTC. FA3 on. Checkpoints deleted.

| | BF16 (Step 0) ms | FP8 ms | FP8 saves | FP8 peak (GiB) |
|---|---|---|---|---|
| Dense | 1798 | 1658 | 7.8% | 47.9 |
| MoE | 2080 | 2062 | 0.9% | 65.4 |
| **Slowdown** | **1.16** | **1.24** | | |

- FP8 helps dense much more than MoE, so the slowdown rises from 1.16x to 1.24x. FP8 converted 97 linear layers in each model; the routed experts are not linear layers and stay in BF16. This supports FP8 as part of the reason for upstream's larger slowdown.
- Step 2 does not show that MoE wins with FP8 on: it tested G only up to 1.16x. The LT comparison is the more exposed one, since its margin is smaller and LT would probably speed up too (not measured).

## 2026-12-20: CORE done, FP8 timing check started

- CORE on the final checkpoints, all 22 tasks, 01:01 to 02:22 UTC (1.34 h):

| Run | CORE |
|---|---|
| M4 | 0.2365 |
| DT | 0.2324 |
| LT | 0.2211 |

- Not used for any decision (Section 4). Seven identical upstream runs spanned 0.0165 (0.2512 to 0.2677). M4 vs DT (0.0041) and M4 vs LT (0.0154) are both inside that span. CORE also ranks DT above LT, the reverse of `val_bpb`.
- FP8 timing check started 02:22 UTC: Step 0's timing flags plus `--fp8`, 100 steps each of dense, then MoE. Speed only. FA3 on.

## 2026-12-20: LT done, CORE started

- LT (dense, depth 20): total training time 483.10 min (8.05 h), final `val_bpb` 0.741725 at step 4,550 (the run's minimum). 4.77B tokens. Wall-clock 8.26 h (16:45 to 01:01 UTC). One epoch, no resume, no crash. Peak 41661.89 MiB (40.7 GiB). FA3 on.
- **M4 vs LT at equal time: margin 0.741725 - 0.735353 = 0.0064, above 0.002, so MoE is clearly better.** One pair; no repeat is required.
- LT's training time is 1.8% below M4's 491.82 min, because its steps ran faster (about 6.38 s) than the Step 0 measurement that set its length (6.50 s). The gap is about 82 steps. At LT's average rate of improvement over its last 550 steps, that is worth about 0.0016, so it does not change the verdict (estimate, not measured).
- Validation: 3.171300 (0), 0.862565 (1,000), 0.819619 (2,000), 0.781497 (3,000), 0.752263 (4,000), 0.741725 (4,550).
- Checkpoints: 2,000 and 4,000 deleted; final kept.
- CORE for M4, DT and LT started 01:01 UTC, one after the other.

## 2026-12-19: DT done, LT started

- DT: total training time 490.10 min (8.17 h), final `val_bpb` 0.751209 at step 16,651 (the run's minimum). Wall-clock 8.53 h (08:13 to 16:45 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- Training time is 0.35% below M4's 491.82 min.
- **M4 vs DT at equal time: margin 0.751209 - 0.735353 = 0.0159, above 0.002, so MoE is clearly better.** One pair at this length; no repeat is required.
- Reporting G (Section 6): DT trained on 1.16x M4's tokens (16,651 / 14,336) and did not catch up, so G > 1.16x at this length.
- Validation: 3.171123 (0), 0.919417 (1,000), 0.889398 (2,000), 0.878351 (3,000), 0.871568 (4,000), 0.865763 (5,000), 0.858033 (6,000), 0.845891 (7,000), 0.834527 (8,000), 0.824523 (9,000), 0.814055 (10,000), 0.803430 (11,000), 0.792745 (12,000), 0.782454 (13,000), 0.772652 (14,000), 0.763526 (15,000), 0.755398 (16,000), 0.751209 (16,651).
- Checkpoints: 2,000 to 16,000 deleted; final kept.
- LT started 16:45 UTC (depth 20, 4,550 steps of 1,048,576 tokens). Pin clean, GPU idle, FA3 on. Step-0 `val_bpb` 3.171300; it differs from DT's because the model is a different size.

## 2026-12-19: DT started

- DT started 08:13 UTC (16,651 steps). Pin clean, GPU idle, FA3 on. Its step-0 `val_bpb` is 3.171123, exactly equal to D1's.

## 2026-12-19: M4 done, expert check, DT and LT lengths

- M4: total training time 491.82 min (8.20 h), final `val_bpb` 0.735353 at step 14,336 (the run's minimum). Wall-clock 8.58 h (23:36 to 08:11 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Last expert imbalance 0.0635 (step 14,300).
- Logged imbalance ran higher mid-run than in M1 and M2, mostly 0.13-0.18 between steps 5,200 and 7,900, then fell as the learning rate decayed.
- Validation: 3.171123 (0), 0.908750 (1,000), 0.876057 (2,000), 0.863067 (3,000), 0.853955 (4,000), 0.846703 (5,000), 0.832019 (6,000), 0.818881 (7,000), 0.805920 (8,000), 0.793256 (9,000), 0.780263 (10,000), 0.767920 (11,000), 0.756354 (12,000), 0.745989 (13,000), 0.737481 (14,000), 0.735353 (14,336).
- Checkpoints: 2,000 to 14,000 deleted; final kept.

**Expert check on M4: WARN.** 0 FAIL, 5 WARN. Same script and thresholds as M1 and M2. The rule for M4 is to stop only on a FAIL, so the queue continues.

- Load CV, layer mean: validation 0.062, training sample 0.066 (last logged value 0.064). Load per expert across all layers: 0.40x to 1.86x the mean.
- Weakest expert contribution: 0.15x its layer's average. Routed / shared output: 0.07-0.96.
- Bias flips (max layer) 19.9%. Near-ties (max layer) 22.6%. Specialization 0.477-0.757. Max expert weight cosine 0.005.
- WARN layer 0: least-used expert at 0.40x the mean load.
- WARN layer 0: busiest expert at 1.86x the mean load.
- WARN layer 0: load CV 0.403.
- WARN layer 2: expert 4 contributes 0.15x the layer's average expert output. New as a warning; the layer's weakest was 0.38x in M1 and M2.
- WARN layer 15: routed output is 0.07x the shared expert's.

| | M1 | M2 | M4 |
|---|---|---|---|
| Layer 0 load CV | 0.198 | 0.298 | 0.403 |
| Layer 2 weakest contribution | 0.38 | 0.38 | 0.15 |
| Layer 14 routed / shared | 0.36 | 0.19 | 0.28 |
| Layer 15 routed / shared | 0.17 | 0.10 | 0.07 |

- The expectation recorded after M2 holds for layer 15, which keeps falling with run length. It does not hold cleanly for layer 14, which rose from M2 to M4. One seed per length.

**DT and LT lengths** (Appendix A, recorded before either run)

- `t_dense` = 211.53 min x 60 / 7,157 = 1.773341 s
- `DT_STEPS` = 491.82 x 60 / 1.773341 + 11 = 16,651.5, rounded down to **16,651**
- `LT_STEPS` = 491.82 x 60 / 6.501 + 11 = 4,550.2, rounded down to **4,550** (depth 20)
- Tokens: DT 8.73B (9.60B with 10% headroom, 215 of 300 shards), LT 4.77B (5.25B, 118 shards). About 13.4B are on disk, so no download is needed. All 300 training shards and `shard_06542` are present.

## 2026-12-19: Data coverage for DT and LT (estimate, M4 running)

- On disk: 300 training shards (00000-00299, no gaps) and the validation shard, `shard_06542.parquet`.
- Tokens per shard: M2 used 84.1 shards for 3.758B tokens, so about 44.7M per shard after cropping. The 300 shards hold about 13.4B training tokens. File sizes in the unread shards match the read ones.
- Needs, using M4's projected training time of 494 min (from its first 2,457 steps):

| Run | Steps | Tokens | Tokens with 10% headroom | Shards with headroom |
|---|---|---|---|---|
| DT | ~16,710 | 8.76B | 9.64B | 216 of 300 |
| LT | ~4,570 | 4.79B | 5.27B | 118 of 300 |

- **No download is needed on this estimate.** Both runs stay within one epoch. DT is shorter than the proposal's 18,600-22,900 steps because the measured slowdown (about 1.16x) is below the assumed 1.3-1.6x.
- If shards were ever added (`shard_00300` onward), from reading the code: validation stays `shard_06542`, because it is always the last file by name. M4 and DT use the default data seed (-1), which reads shards in name order, so new shards come after 00299 and the order of the first 300 does not change. This does not hold with `--data-seed` 0 or higher (D1b, M1b): the shuffle depends on the number of shards.
- After M4, before DT: recompute DT's tokens from M4's measured training time, and download only missing shards if short. When DT starts, its step-0 `val_bpb` must equal D1's 3.171123 exactly; if not, stop and tell the user.

## 2026-12-18: M4 started

- M4 started 23:36 UTC (14,336 steps, 7.5B tokens), after the updated margin was recorded and pushed. Pin clean, GPU idle, FA3 on.

## 2026-12-18: M1b done, noise and updated margin

- M1b (seed 1, data seed 1): total training time 122.93 min (2.05 h), final `val_bpb` 0.785239 at step 3,584 (the run's minimum). Wall-clock 2.18 h (21:24 to 23:35 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Last expert imbalance 0.0618 (step 3,500).
- Noise (Section 4): the MoE-minus-dense gap was 0.01438 for M1 vs D1 and 0.01323 for M1b vs D1b, a change of 0.0012.
- **Updated "clearly better" margin: 0.002.** The change is smaller than 0.002, so the threshold is not raised. Recorded before M4 started.
- The average 1x margin is 0.0138, so MoE is clearly better at 1x in both pairs. Earlier verdicts (M2 vs D2 0.0171, M1 vs D1T 0.0082) stand.
- From the seed and data order alone, dense moved by 0.0008 and MoE by 0.0004. This is one repeat at 1x; noise at 4x may differ.
- Validation: 3.171513 (0), 0.907888 (1,000), 0.844223 (2,000), 0.800195 (3,000), 0.785239 (3,584).
- Checkpoints: 2,000 deleted; final kept.

## 2026-12-18: D1b done, M1b started

- D1b (seed 1, data seed 1): total training time 105.94 min (1.77 h), final `val_bpb` 0.798469 at step 3,584 (the run's minimum). Wall-clock 1.88 h (19:31 to 21:24 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- D1b is 0.0008 below D1 (0.799244), from the seed and data order alone.
- Validation: 3.171513 (0), 0.917168 (1,000), 0.856441 (2,000), 0.813822 (3,000), 0.798469 (3,584).
- Checkpoints: 2,000 deleted; final kept.
- M1b started 21:24 UTC with the same seed and data order. FA3 on.

## 2026-12-18: Planned after Step 2 (decided before M4)

- FP8 timing check. After Step 2's runs and before the Step 2 gate decision: time about 100 steps each of dense and MoE at depth 16 with the existing `--fp8` flag. This measures speed only, with no learning comparison and no code change. It tests whether FP8 explains upstream's larger slowdown, and it feeds into the gate decision.
- Reducing MoE overhead (Section 9 speed job). After the Step 2 gate, before Step 3. First, take a per-operation profile of all four parts, sorting and recombining, expert matmuls, other and the optimizer, with forward and backward separate. That includes how much time converting weights to bf16 takes. Then rank possible fixes by expected saving. Rules: bit-identical outputs and gradients, proven by a test against the current code; no custom kernels; any change to code that dense also runs applies to dense too, and both step times are re-measured; a new pin before any Step 3 run. The GPU budget is capped (amount to be set). Step 2's equal-time runs are repeated only if M4 did not beat DT or LT.
- Prototype on branch `moe-speed` (`eb6deb7`), separate from the study branch and CPU-tested only. Scope: only dispatch, sending tokens to experts, is rewritten. A fully fused version changed results at the rounding level when compiled with bf16, so the return path (combine) is unchanged. Bit-identical to the pinned code on CPU: outputs, gradients, compiled and eager, fp32 and bf16, 6 training steps. Expected saving is about 20 ms per step for the bit-identical version and about 35 ms for the fused one, a slowdown of roughly 1.16x to 1.15-1.14x. `scripts/moe_speed_bench.py` checks bit-identity on GPU and times both versions. Run it after the Step 2 gate, as described in the next item.
- MoE speed bench. After the user's Step 2 gate decision and before any Step 3 run. Not run yet. This replaces the earlier rule to run it only from a separate worktree, for this one run.
  1. With no run on the GPU and no tracked changes, in `/workspace/nanochat`: `git fetch origin moe-speed && git checkout moe-speed`. Confirm HEAD starts with `327cf3e`.
  2. In one detached tmux session, with `tee` to `run_records/logs/speed_bench.log`: `python -m scripts.moe_speed_bench && python -m scripts.moe_speed_bench --part=weight-cache`. About 1 hour, budget $8. If it is heading past that, or anything fails, stop and tell the user. No retries with different flags.
  3. Switch back to `small-scale-moe` and confirm the pin check against `e451268` is clean.
  4. Give the user both printed summaries verbatim, including any WARNING. Add an entry here with the results, time and cost, labeled as the speed study, separate from the study results.
  5. Wait for the user's go before starting Step 3.

## 2026-12-18: Expert health check (M1, M2)

- Run before D1b at the user's request, with `run_records/expert_check/expert_check.py --tags M1 M2` on the final checkpoints. Measurement only; thresholds were fixed in the script before any result. 4,194,304 validation tokens per model.
- **M1: PASS.** 0 FAIL, 0 WARN.
  - Load CV, layer mean: validation 0.037, training sample 0.041. Worst layer 0.198 (layer 0).
  - Load per expert across all layers: 0.63x to 1.36x the mean.
  - Weakest expert contribution: 0.38x its layer's average. Routed / shared output: 0.17-0.89.
  - Bias flips (max layer) 11.8%. Near-ties (max layer) 12.1%.
  - Specialization (NMI above shuffled baseline): 0.452-0.757. Max expert weight cosine: 0.003.
- **M2: WARN.** 0 FAIL, 3 WARN.
  - Load CV, layer mean: validation 0.047, training sample 0.050. Worst layer 0.298 (layer 0).
  - Load per expert across all layers: 0.47x to 1.58x the mean.
  - Weakest expert contribution: 0.38x its layer's average. Routed / shared output: 0.10-0.92.
  - Bias flips (max layer) 15.5%. Near-ties (max layer) 16.9%.
  - Specialization (NMI above shuffled baseline): 0.469-0.737. Max expert weight cosine: 0.004.
  - WARN layer 0: least-used expert at 0.47x the mean load (warning level 0.5).
  - WARN layer 0: busiest expert at 1.58x the mean load (warning level 1.5).
  - WARN layer 15: routed output is 0.10x the shared expert's (0.097; warning level 0.10).
- Training-sample load CV against the last logged value: M1 0.041 vs 0.050, M2 0.050 vs 0.052. Both are close. The last five logged values range over 0.043-0.069 (M1) and 0.049-0.055 (M2).
- Both flagged layers moved the same way from M1 to M2: layer 0 CV 0.198 to 0.298, with the same experts busiest (1) and least used (2); layer 15 routed / shared 0.17 to 0.10, and layer 14 0.36 to 0.19. These are two runs of different length with the same seed, so a trend with length is suggested, not shown.
- Under the user's rule, any WARN stops the queue, so D1b was held.
- Reviewed by the user: no dead or non-contributing experts. Layer 0's imbalance is expected for MoE in the first layer; no tokens are dropped. Layer 15's routed output shrinking relative to the shared expert (0.17 to 0.10 from M1 to M2; layer 14: 0.36 to 0.19) is a finding, not a fault. Recorded before Step 3 as an expectation: if this holds in M4, MoE in the last layers may help least, which bears on the last-4 and last-8 placements.
- None of the warnings blocks the study. The user resumed the queue, and D1b started 19:31 UTC with FA3 on. The GPU was idle from 19:24 UTC.

## 2026-12-18: D1T done

- D1T: total training time 121.96 min (2.03 h), final `val_bpb` 0.793049 at step 4,128 (the run's minimum). Wall-clock 2.17 h (17:13 to 19:23 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- Training time is 0.1% below M1's 122.14 min, inside the 5% limit.
- M1 vs D1T at equal time: margin 0.793049 - 0.784864 = 0.0082, above 0.002, so MoE is clearly better at M1's training time. Added after seeing M1; it does not change the Step 2 plan.
- Validation: 3.171123 (0), 0.918070 (1,000), 0.865733 (2,000), 0.823943 (3,000), 0.795080 (4,000), 0.793049 (4,128).
- Checkpoints: 2,000 and 4,000 deleted; final kept.

## 2026-12-18: Step 2 approved

- Step 1 gate: MoE is clearly better at 2x (margin 0.0171), so the Section 6 rule says continue. The user approved Step 2, with a cap of $265 for Steps 0-2. D1T's result will be recorded but does not change this plan.
- Order: D1T (running), D1b, M1b, then the noise and the updated "clearly better" margin (Section 4) recorded here, then M4, then the `DT_STEPS` and `LT_STEPS` calculation recorded here, then DT, LT, and CORE for M4, DT and LT. One job at a time. Stop at the Step 2 gate.
- LT uses depth 20, because the Step 0 slowdown (1.16x) is below 1.5x.
- D1b and M1b are queued in tmux with the Appendix A commands. Each starts only if the run before it exited 0 with FA3 on, the pin check prints nothing, FA3 loads and the GPU is idle. M4 is not queued, because the margin must be recorded first.
- The crash policy below applies.
- Added to the plan by the user after the M1 and M2 expert check: run the same check on M4 when it finishes, before DT starts, with the same thresholds. Stop only on a FAIL; report any WARN.

## 2026-12-18: M2 done

- M2: total training time 244.41 min (4.07 h), final `val_bpb` 0.755992 at step 7,168 (the run's minimum). Wall-clock about 4.3 h (12:55 to 17:13 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Last expert imbalance 0.0525 (step 7,100).
- Validation: 3.171123 (0), 0.908524 (1,000), 0.873241 (2,000), 0.847521 (3,000), 0.819404 (4,000), 0.794624 (5,000), 0.773454 (6,000), 0.757643 (7,000), 0.755992 (7,168).
- M2 vs D2 at 2x: margin 0.773089 - 0.755992 = 0.0171, above the 0.002 threshold, so MoE is clearly better at 2x. Under the Step 1 rule, this points to Step 2. Step 2 is not approved; asking the user before continuing.
- Speed: M2 median about 2,045 ms per step vs D2 about 1,775 ms, a slowdown of about 1.15x. Consistent with M1.
- Checkpoints: 2,000, 4,000 and 6,000 deleted; final kept.

## 2026-12-18: D1T added

- D1T was added after seeing M1, not in the original plan. It is dense, depth 16, given M1's training time: steps 4,128 = M1 total training time (122.14 min) / (D1 total training time 105.99 min / 3,573 steps) + 11. The formula gives 4,129 with rounding; 4,128 is the approved number.
- Command: `python -m scripts.base_train $D16 --num-iterations=4128 --run=D1T --model-tag=D1T`. Margin rule 0.002 and the short-run crash policy apply.
- Comparison: M1 vs D1T at equal time (D1T val_bpb minus M1 val_bpb).
- Queued in tmux `D1T` to start after M2 exits 0. It checks the pin and that the GPU is idle first, and it waits on `run_records/logs/M2.status`.

## 2026-12-18: Policies: crashes and tests

Decided before any run crashed.

- Crashes. Resume is approximate upstream: the packing buffer isn't saved in checkpoints, so a resumed run sees slightly different data from its pair.
- If a short run (D1, M1, D2, M2, D1b, M1b) crashes, restart it from step 0 and ignore its checkpoints. This keeps each equal-token pair on identical data, and costs at most about 4 GPU-hours.
- If M4, DT or LT crashes, resume it from its last checkpoint with `--resume-from-step`. From Total training time, subtract the first resumed step's time minus the run's median step time, which removes the recompilation. Note the resume in the run's row.
- If a comparison involving a resumed run is too close to call, run its required repeat from step 0.
- Tests. `test_every_parameter_trains` fails on the pod for environment reasons: FA3 is selected for a model on the CPU, and compiling on the CPU needs setuptools, which isn't installed. It doesn't affect training. The test-only fix is to force SDPA in the test and run the optimizer without compiling. It waits until after Step 2, because `tests/` is under the code pin (`e451268`).

## 2026-12-18: Upstream check

- master (`92d63d4`, unchanged since 2026-07-03) is 58 commits past moe3's branch point `4e014d3`. None changes the architecture, hyperparameters, schedule or data pipeline.
- Training-related upstream commits: `a9d0a86` (optimizer classes merged; same math on one GPU), `e02b339` (AdamW math in fp32 for bf16 embeddings; affects dense and MoE alike) and `92d63d4` (FLOP estimate; reporting only).
- Our only needed fix, `2ce972a` (token_bytes from raw token bytes), is on this branch as the cherry-pick `f7e6255`.
- CPU test (reported, not re-run in this checkout): 30 steps of a depth-4 dense model gave identical weights in fp32 and losses within 1e-3 in bf16.
- No rebase.

## 2026-12-18: D2 done

- D2: total training time 211.53 min (3.53 h), final `val_bpb` 0.773089 at step 7,168 (the run's minimum). Wall-clock about 3.72 h (09:11 to 12:54 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- Validation: 3.171123 (0), 0.918890 (1,000), 0.886401 (2,000), 0.861768 (3,000), 0.835090 (4,000), 0.811819 (5,000), 0.791032 (6,000), 0.774852 (7,000), 0.773089 (7,168).
- Checkpoints: 2,000, 4,000 and 6,000 deleted; final kept.
- M2 started 12:55 UTC from the queued wait; log shows step-1 FA3 and training underway.

## 2026-12-18: D2 and M2 started

- D2 started 09:11 UTC (7,168 steps, 3.76B tokens). M2 is queued in tmux `M2` and starts only if D2 exits with status 0; it waits on `run_records/logs/D2.status`.
- Expected: D2 about 3.6 h, M2 about 4.3 h. Total run time about 8 h.

## 2026-12-18: M1 done

- M1: total training time 122.14 min (2.04 h), final `val_bpb` 0.784864 at step 3,584 (the run's minimum). Wall-clock about 2.17 h. One epoch. Last expert imbalance 0.0504 (step 3,500).
- M1 vs D1 at 1x: margin 0.799244 - 0.784864 = 0.0144, clearly above 0.002 (about 7x the threshold). Under the rule, MoE is clearly better at 1x, but Step 1's action depends on 2x (M2 vs D2).
- Validation: M1 0.906869 (1,000), 0.843749 (2,000), 0.799910 (3,000), 0.784864 (3,584). D1 at the same steps: 0.917299, 0.857093, 0.814522, 0.799244.
- Speed: M1 median 2,046 ms per step vs D1 1,780 ms, a slowdown of 1.15x. Consistent with Step 0.
- Checkpoints: step 2,000 deleted, final kept.

## 2026-12-18: D1 done

- D1: total training time 105.99 min (1.77 h), final `val_bpb` 0.799244 at step 3,584 (the run's minimum). Wall-clock about 1.9 h including validation and saving. One epoch. Checkpoints: step 2,000 deleted, final kept.
- Validation trace: 3.171123 (step 0), 0.917299 (1,000), 0.857093 (2,000), 0.814522 (3,000), 0.799244 (3,584).

## 2026-12-18: Step 1 started

- Code frozen at `e451268`. Later commits change only `dev/MOE_LOG.md`.
- Runs use the Appendix A commands exactly. `WANDB_MODE=disabled` is set in the environment of each run, as in the pre-D1 test.
- Order: D1, M1, D2, M2, one at a time. Each one's FA3 line is checked before the next starts. Review after M2.

## 2026-12-18: Pre-D1 test and re-cost

Short full-MoE run with the Step 1 settings, 40 steps, approved by the user. Covers paths `step0_check` skips. No code change needed.

- Validation, mid-run checkpoint, resume and `CORE` scoring all run on the GPU. `CORE` used 20 examples per task; its data is now downloaded.
- Resume restores the model exactly: `val_bpb` at step 20 is 1.869946 before and after. Step time is unchanged.
- Resume does not repeat the data exactly. It skips to the next row group, so later batches differ: `val_bpb` at step 40 was 1.716892 uninterrupted and 1.715952 resumed. Disclose any resumed run, since its pair no longer sees identical data.
- The first step after a resume includes compilation (~20 s instead of ~2 s) and counts in `Total training time`. Subtract the excess from any resumed run.
- Each validation takes roughly 75-80 s for MoE, about 4% extra at every 1,000 steps.
- Test checkpoints deleted.

Re-cost at $4.39 per hour, from measured step times plus 3-4% for validation:

| | GPU-hours | Cost |
|---|---|---|
| Step 1 | ~12 | ~$53 |
| Repeat pair | ~4 | ~$17 |
| Step 2, including the repeat pair | ~30 | ~$131 |
| Steps 0-2, including `CORE` | ~45 | ~$197 |

At a 1.16x slowdown DT is about 16,600 steps (4.6x), shorter than the proposal's 18,600-22,900. Data: about 13.6B usable tokens after cropping (D1 used 1.88B in 41-42 shards), enough for every run.

---

## 2026-12-18: Step 0 check results (FA3 confirmed in all five logs)

Median ms per step after step 10, peak memory in GiB (from MiB / 1024), last expert imbalance. Depth 20 for the larger dense model, because the MoE slowdown is below 1.5x. Single run each. No OOM.

- MoE slowdown is 1.16x (all 16 layers), 1.04x (last 4), 1.08x (last 8). Below upstream's 1.3-1.6x, so the proposal's Step 1-2 budget (based on 1.3-1.6x) is conservative. To re-cost from measured times.
- Imbalance is from step 300 for full MoE but step 0 for the partial runs (read every 100 steps, and those runs end at 100), so the partial readings say nothing about trained balance.
- Gate after Step 0: waiting for the user's decision before Step 1.

## 2026-12-18: Step 0 checks stopped, GPU profile

**First `step0_check` run is invalid.** Flash Attention 3 did not load, so it fell back to SDPA, which is much slower with sliding windows.

- Cause: the pod sets `HF_HUB_ENABLE_HF_TRANSFER=1` without the `hf_transfer` package, so the kernel download failed. `nanochat/flash_attention.py` hides the error and training only prints a warning.
- Fix: downloaded once with `HF_HUB_ENABLE_HF_TRANSFER=0`. The kernel is now cached on the network volume and loads with the default environment. No code or package change.
- Stopped during the full MoE check, because the later checks would have used FA3 and mixed the two. Logs kept in `run_records/sdpa_fallback`.
- SDPA timings, not used: dense 3,159 ms per step, full MoE 3,451 ms (1.09x). Last MoE imbalance 0.179 at step 200.
- Before every run, check that the log says `Using Flash Attention 3`.

**GPU profile** (`scripts/step0_profile.py`, FA3, compiled, batch 32, 2 profiled steps). GPU kernel time in ms per step:

| Component | Dense | MoE | Difference |
|---|---|---|---|
| Attention | 496 | 488 | -8 |
| MLP or expert matmuls | 552 | 616 (281 shared, 336 routed) | +65 |
| Token sort and recombine | 0 | 114 | +114 |
| `lm_head` matmuls | 133 | 132 | -1 |
| Other (activations, norms, rotary, loss, router) | 513 | 575 | +62 |
| Optimizer | 18 | 54 | +37 |
| Total | 1,711 | 1,979 | +267 |
| of which forward / backward | 560 / 1,134 | 664 / 1,261 | +104 / +127 |

- Unprofiled step time, median of 20 steps: dense 1,786 ms, MoE 2,080 ms, so a slowdown of about 1.16x. Preliminary: `step0_check` gives the official number. It is below upstream's 1.3-1.6x.
- Sorting and recombining tokens is the largest single cost (about 43% of the extra kernel time), then expert matmuls, then other.
- "Other" holds kernels that `torch.compile` fused across components.

**Tests:** the 11 new ones pass. `test_every_parameter_trains` (3 cases) fails on this pod: with the GPU visible it calls FA3 on a CPU model, and with it hidden the CPU compiler needs `setuptools`, which is not installed. All pass with the GPU hidden and `setuptools` added temporarily.

---

## 2026-12-18: Data

- 300 training shards (`shard_00000`-`shard_00299`) and the validation shard (`shard_06542`) are in `~/.cache/nanochat/base_data_climbmix`. No other files.
- Tokenizer in `~/.cache/nanochat/tokenizer`: vocab 32,768, `token_bytes` length 32,768. Loads cleanly.
- Validation shard: 84,992 rows.
- Network volume: 33 GB used, 340 GB free.

---

## 2026-12-17: Infrastructure

- Study branch `small-scale-moe` on the fork, with the Step 0 patch as `b484558`.
- RunPod pod with one H100 and a network volume at `/workspace`. `HOME` points to `/workspace/home`, so tools, logins, the Python environment, data and checkpoints survive pod deletion; only the container disk is lost.
- OpenSSH ignores `HOME` and reads `/root/.ssh`, so git pushes use a repo-scoped deploy key through `core.sshCommand` in the global git config.

---

## 2026-12-16: Step 0 code, tested on CPU

Added to `moe3` plus the tokenizer fix:

- `--seed`: weight initialization seed (default 42, as before).
- `--data-seed`: shuffles the training shards only. The validation shard is the last file and never moves. Resuming with a different data seed is rejected, because the saved data position indexes the shuffled list.
- `--moe-last-n`: MoE only in the last N layers (default -1, all layers).
- MoE load imbalance printed to the console every 100 steps, not only to Weights & Biases.
- `scripts/step0_check.py`: records the environment, runs the short checks and prints a summary. Picks depth 20 or 22 for the larger dense model from the measured slowdown.
- `tests/test_step0.py`: 16 tests. Full suite: 29 passed, 10 skipped (need Flash Attention 3 on a GPU).

CPU results (tiny models, synthetic text; nothing here says anything about quality or GPU speed):

- Default options match the original code exactly: dense with compilation off, MoE with compilation on.
- Compiled dense runs on CPU differ slightly from run to run in the original code too (`val_bpb` within about 1e-6). The GPU noise floor still has to be measured.
- Partial MoE keeps compute per token within 0.1% of dense, and every parameter trains.
- Resume works with shuffled data and partial MoE. Partial-MoE checkpoints load, evaluate and generate.

Findings:

- **Compile limit.** The Muon step compiles once per matrix shape. Partial MoE has 8 shapes, exactly PyTorch's default limit, and lowering the limit to 7 reproduced the crash. The patch raises it to 16.
- **Balance needs more than 100 steps.** It is read every 100 steps, so a 100-step check reports only step 0. The MoE check runs 301 steps.
- **Weight decay ignores run length.** It is set from model size only. By the repository's own scaling logic, M4 gets about 2.7x too much, DT about 3.5-4.3x, and LT about the right amount. Kept as is and disclosed; revisit if M4 vs DT or M4 vs LT is close.
- **Upstream figures are unconfirmed.** The 1.1x compute-efficiency gain and 1.3-1.6x slowdown come only from the `moe3` commit message. D1 and M1 are the first attempt to reproduce them.

---

## 2026-12-16: Design

Question: at what training length, if any, does MoE's learning gain (G, dense tokens needed to match MoE's `val_bpb`) exceed its slowdown (S, step-time ratio)? Compute per token is matched (1.585 vs 1.586 GFLOPs), so MoE wins on time exactly when G > S.

- **Equal time, not equal tokens, decides.** If MoE wins at 4x, its gain lies beyond a 4x dense run and could only be extrapolated. A dense model given M4's training time (DT, about 5-6.5x) tests G > S directly.
- **A larger dense model given the same time (LT)** checks that MoE is a good use of the time, not just better than an over-trained depth-16 model.
- **Margins:** "clearly better" is at least 0.002 `val_bpb`, raised if the repeat pair shows more noise. Closer results are repeated once, then called a tie.
- **No tuning in Steps 0-2,** and none of MoE alone. All rules were fixed before any GPU run.
- Prior work: Krajewski et al. (2024) found MoE needs longer training to compete, but measured compute, mostly at 16-66B tokens with 64x expansion. This study measures wall-clock time at 2-12B tokens.
