# 0189d — SWAD on the F-B trajectory, 3 seeds, L1 head (DESIGN r1)

Status: DESIGN r1, DRAFT, awaiting Head LOCK. No code, no run, no seal until LOCK.
Hongi GO: relayed by Head 2026-11-05 00:23 UTC+8 (PRIMARY B1-SWAD×L1, mandatory same-run control F-B×L1, real B3, 3 seeds, locked SWAD window).
Disclosure, not lock-blind: the PRIMARY was chosen after 0189c's post-hoc descriptive row (B1-SWAD×L1, seed 56, t0 picked per fold).
So 0189d is a pre-registered confirmation of a post-hoc lead. Seed 56 snapshots are re-used and are NOT independent evidence (§4.4, Q4).
The SWAD window below is fixed from the cosine LR schedule and the SWA/SWAD literature, not from any 0189c or 0189b score.
The locked window [26,50] is deliberately not one of 0189c's grid points {20,30,40}.

## Why
0189b/0189c had four defects. 0189d fixes each one and then asks the one question that 0189c could only hint at.
- (i) B3 ≡ B2 bit-exact: the SWAD flag only wrote snapshots and the head always read `final`.
- (ii) There was no t0 selection.
- (iii) Seed 58 trained on seed 57's holdout split.
- (iv) The bootstrap appended NaN on degenerate draws.

## 1. Clinical hypothesis
- Sleep-EEG micro-architecture carries cognitive-impairment signal: spindle and slow-oscillation density, N3 depth, and fragmentation.
- That signal is partly masked by site-specific acquisition: montage and impedance, amplifier filters, scorer conventions, and population mix.
- A self-supervised encoder at a sharp minimum fits those site idiosyncrasies of its pretraining pool.
- SWAD (Cha et al., NeurIPS 2021) shows that a dense uniform weight average over the low-LR tail of training lands in a flatter minimum.
- SWA (Izmailov et al., 2018) is the coarse version of the same idea. Flat minima transfer better under domain shift.
- Hypothesis H1: SWAD-averaging the label-free F-B (0150) NT-Xent trajectory gives a more site-robust night representation.
- Under H1, a fixed head (L1) ranks CI-vs-control better on the held-out site than the same run's final encoder (SWAD effect) and than F-B (PRIMARY).
- The target is the held-out sites I0006/I0002. S0001 is report-only.
- H1b (secondary): the same holds on the stage-conditional NT-Xent trajectory (B2 → real B3).

## 2. Representation
- Encoder: unchanged 0150 recipe. 5×[Conv1d k7 s2 + GroupNorm(8) + GELU], 128-d, 6 encoder configs.
- Training: AdamW lr 1e-3, wd 1e-4, cosine LambdaLR to 0 over 50 epochs, batch ≤ 256.
- Norm layers: GroupNorm only, with no BatchNorm (a refusal guard exists in ssl0189b). Weight averaging therefore needs no BN-statistics recalibration.
- Trajectories:
  - B1 = the F-B NT-Xent objective, bitwise the 0150 trajectory when split and seed match.
  - B2 = the 0189b stage-conditional NT-Xent objective (`stage_ntxent`).
- SWAD encoder: uniform average of `analysis_epXXX.pt` encoder state_dicts over epochs 26, 28, …, 50. That is exactly 13 snapshots, LOCKED (§2.1).
  - Embedding: the averaged encoder embeds every usable night with no data-dependent statistics, so the step is not transductive.
- Final encoder: `final.pt` (epoch 50) of the same run.
- Holdout split per seed: `ssl0150.split_holdout(ids, fold, seed)` = `default_rng([seed, 150, sum(map(ord, fold))])`, 10% of pool nights.
  - This mirrors run_0150.py:277 (inside the seed loop) and fixes 0189b run0189b.py:~252 (`seeds[0]`).
  - The holdout is only the logged NT-Xent sanity loss. It is never used for stopping or selection.

### 2.1 SWAD window lock (proposal; alternatives are in Q1)
- **Locked: t0 = 26, tend = 50, stride 2, 13 snapshots, uniform weights.**
- Rationale (label-free, schedule-derived): the LR factor is ½(1+cos(πt/T)), with T = 50 epochs.
  - From epoch T/2 = 25 on, the LR is ≤ ½ of peak. This is the low-LR tail where SWAD/SWA average.
  - SWAD averages after the validation-loss plateau begins. SWA typically averages the last 25–50% of the budget.
  - The first saved snapshot ≥ 25 is epoch 26.
- Why this choice:
  - It uses the second half of the budget, the conservative end of the SWA range.
  - It keeps enough snapshots (13) to average out per-step noise.
  - It is not a 0189c grid point, so no 0189c per-fold pick leaks in.
- No per-fold or per-seed selection: the same window for every (arm, fold, encoder, seed). There is no inner proxy, so inner-CV is not needed.
- Hard check: the averaging step asserts that the snapshot set is exactly {26, 28, …, 50} (13 files).
  - `ssl0189b.average_encoder_window` silently averages whatever files exist. 0189d wraps it with an exact-set assertion, rc 5 on mismatch.

## 3. Compared arms (all with head L1 = arm0167.fit_any(arm_cfg("P4", 0.1, 5.0)), outer-fold only)
| id | encoder | trajectory | consumed tag | role |
|---|---|---|---|---|
| A1 | B1-SWAD[26,50] | F-B (0150) | `swad26_50` | PRIMARY |
| A0 | B1-final (= F-B encoder) | same run as A1 | `final` | mandatory same-run control |
| A3 | B3 = B2-SWAD[26,50] | stage-cond NT-Xent | `swad26_50` | SECONDARY (H1b) |
| A2 | B2-final | same run as A3 | `final` | same-run control for A3 |
| REF | F-B rB__fb (0150) | — | 0160 embeddings + F-B head | fixed comparator, SSM 0.776075151363835 |

- Seeds: 56/57/58 for every arm. The head seed equals the encoder seed (0150/0189a convention); L1 seeds via `default_rng([seed, j])`.
- **Seed ensemble = rank average, inductive.**
  - Per (arm, fold) there are 18 members (6 encoders × 3 seeds). Each member's test scores are percentile-ranked against its own fit-set score reference (`core0150.branch_rank`).
  - Members are averaged over encoders, then over seeds (nanmean).
  - This deliberately differs from 0189b `cmd_head`, which used linspace ranks over the held-out nights. 0189d uses only the inductive form.
- No L2/L4 and no fusion rows in 0189d (Q9).

## 4. Contrasts and gates
All contrasts use paired within-site bootstrap: n_boot 2000, seed 20261021, vendored `ssm_core.boot_draws` + `arm_ssm_boot` + `rescore_0165.contrast_ci80`.
- `impute_half`: NaN AUROC → 0.5. Percentiles are finite-only (`pctl`); this fixes 0189b defect (iv).
- **CI80 and CI90 only.** ci95 keys are stripped before writing. No non-inferiority anywhere, not in files and not in prints; the selftest greps for both.
- SSM = ½(I0006 + I0002) auroc_age. S0001 is report-only.

### 4.1 PRIMARY gate (the only confirmatory test)
C1: A1 vs REF. **WIN iff Δ_SSM > 0 and CI_low80 > 0.** Otherwise NO-WIN.

### 4.2 Required reports for C1 and A3-vs-REF
| report | definition | role |
|---|---|---|
| old softgate | SSM + CI_low80 + ½·CI_high80, vs REF | Hongi softgate |
| softgate-S | CI_low80 + ΔS0001 > 0 | descriptive flag, not a gate |
| per-site class | I0006-only / I0002-only / both / neither, from per-site point Δ > 0 | per-site Δ with CI80/CI90 shown (Q5) |
| S0001 bonus | ΔS0001 with CI80/CI90 | report-only |

### 4.3 Attribution contrasts (descriptive; each with Δ, CI80, CI90, per-site)
- C2 SWAD effect: A1 vs A0 (same runs, same head; only the weight average differs).
- C3 head effect: A0 vs REF (same 0150 encoders; L1 vs the F-B head).
- C4 SWAD effect on B2: A3 vs A2.
- C5 objective effect: A2 vs A0.
- C6: A3 vs A1.
- SECONDARY: A3 vs REF with the same rule as C1, labelled SECONDARY, non-confirmatory (Q2).

### 4.4 Independence line (descriptive)
- C1 and C2 recomputed on the seed 57 + 58 ensemble only (12 members). This is the part that is new evidence relative to 0189c.
- Pre-registered wording: "replicates on new seeds" iff Δ > 0 there. Otherwise "not replicated on new seeds".
- Per-seed C1 Δ (56, 57, 58) is listed. The gate itself stays on the 3-seed ensemble per Hongi GO (Q4).

### 4.5 Pre-registered verdict wording
- WIN + C2 Δ > 0: "SWAD confirmed over F-B and over same-run final."
- WIN + C2 Δ ≤ 0: "gain attributable to head, not SWAD."
- NO-WIN: "SWAD lead from 0189c not confirmed."

## 5. Lineage and parity (rc 7 on any failure unless noted)
- R0 refgate: REF SSM 0.776075151363835 (I0006 0.7413394919168591, I0002 0.8108108108108109), N = 1051, recomputed from vendored files.
- R1 reuse of 0189b B1 seeds 56 (stage A) and 57 (stage B):
  - `final.pt` encoder tensors must equal the 0150 F-B `final.pt` for the same (fold, encoder, seed) bitwise.
  - The per-epoch train_loss/holdout_ntxent history must equal 0150's history exactly (loss-log parity).
  - The 13 snapshot files must exist, each with ep and seed matching.
- R2 seed 58 B1 retrain (correct split):
  - Holdout ids must equal `ssl0150.split_holdout(use, F, 58)`, with n_pool/n_holdout equal to 0150's meta.
  - The final must equal 0150 seed 58 final bitwise (Q3), and the history must equal 0150's.
- R3 B2 seed 56 source: 0189b B3 stage-A seed 56 run (B2 objective, snapshots written).
  - Requires final md5 == 0189b B2 seed 56 final md5 and an equal history. This proves B3 ≡ B2 and lets one run supply both A2 and A3.
  - Else retrain B2 seed 56 (+18 jobs; Q10).
- R4 B2 seeds 57/58 retrain: per-seed split parity as in R2. There is no external bitwise reference, so record md5s and history only.
- R5 embedding parity:
  - The 0189d embed of 0189b B1 seed 56 `final` must equal 0189b `B1/{F}/{enc}/seed56_final.npy` bitwise (array compare).
  - The 0189d average over [20,50] of the same snapshots, embedded, must equal 0189b `seed56_swad20.npy` (array compare).
  - This validates the averaging and embed code path only. That [20,50] encoder is never scored.
- R6 averaging architecture: assert every snapshot's enc_cfg matches the `build_models` architecture (state_dict keys and shapes equal).
- Reading 0189b checkpoints, histories and embeddings for parity is allowed. No 0189b score or result file is read.

## 6. Steps
| step | device | what |
|---|---|---|
| S0 | CPU | refgate R0, inventory of the reused 0189b/0150 files, R1/R3/R6 checks |
| S1 | GPU | 54 pretrain jobs (§7), ckpt_dir `work/ckpt/{B1,B2}/{F}/{enc}/seed{s}`, snapshots 20..50 step 2 + final |
| S2 | CPU | R2/R4 parity on new runs |
| S3 | CPU | SWAD average [26,50] + embed. New embeddings only, write-once `xb` |
| S4 | CPU | L1 heads, 4 arms × 3 folds × 6 enc × 3 seeds = 216 fits; per-(arm,fold) inductive rank ensemble; scores `work/scores/{arm}__{F}.npz`, one file per fold (no shared arrays) |
| S5 | CPU | bootstrap C1–C6, independence line, softgates, per-site classes → `results/` |
| S6 | CPU | REPORT.md + MD5SUMS last |

- S3 embeddings:
  - New for A1/A3: 108 (54 each).
  - New for A0: 18 (seed 58). New for A2: 36 (seeds 57/58).
  - Copied by array (declared identities): A0 seeds 56/57 from 0189b B1 `seed{s}_final.npy`; A2 seed 56 from 0189b B3/B2 `seed56_final.npy`.
- Stages S0, S3 (for the reused seeds 56/57 of B1 and seed 56 of B3) and S4/S5 on those members can run before the GPU step. The final S4/S5 needs all seeds.

## 7. Compute and queue
- GPU jobs:
  - B1 seed 58: 3 folds × 6 enc = 18 jobs.
  - B2 (with snapshots) seeds 57/58: 36 jobs.
  - Total 54 jobs, each producing both final and SWAD snapshots for its run.
  - Nothing else is retrained. B1 56/57 and B2/B3 56 are re-used after R1/R3.
- GPU-h estimate: 0189b DESIGN gives screen ≈ 5.5 GPU-h / 54 pretrains and stage B ≈ 3.6 GPU-h / 36, about 6.1 min per job.
  - 54 × 0.10 ≈ **5.5 GPU-h**, with B2's stage-conditional loss assumed to be at most +20%, so 5.5–6.6 GPU-h.
  - Wall time ≈ 2.0–2.3 h at 3 concurrent jobs.
  - PENDING_HEAD: replace with the observed elapsed_s from the 0189b server pretrain logs.
- VRAM: estimate 1300 MB per job (0150 observed ~1192 MiB). At 3 concurrent jobs, require free ≥ 3×1.3 + 2 GB headroom ≈ 5.9 GB, else fewer workers.
- `--device auto`; guards on min free GPU MB.
- CPU estimate:
  - S3: 162 new embeddings. PENDING the per-embedding time from the 0189b embed log; guess 1–2 min each, about 3–5 h on 1 worker, 1.5–2.5 h on 2 workers at OMP 4.
  - S4: about 20 min. S5: about 10 min.
- Queue proposal (current: 0190 running → 0192 → 0198):
  - CPU-only S0 and the reused-seed S3 run now, alongside 0190: CPU only, `CUDA_VISIBLE_DEVICES=""`, OMP/MKL ≤ 8 total.
  - The GPU step S1 slots after 0192 and before 0198. It is short (~2 h wall) and unblocks the full S3–S6.
  - Alternatively it runs concurrently with 0192 if free VRAM ≥ 5.9 GB. Head decides (Q6).

## 8. Selftests (CPU, synthetic; each targets a past defect)
- T1 consumed-embedding distinctness: across A0–A3 at every (fold, enc, seed), consumed embedding md5s are pairwise distinct.
  - The exceptions are only the declared cross-package identities (A0 56/57 ≡ 0189b B1 final; A2 56 ≡ 0189b B2/B3 final), which are listed in pins.
  - A1 ≠ A0 and A3 ≠ A2 are asserted explicitly. This would have caught defect (i).
- T2 SWAD consumption: for A1/A3 the head loader's resolved path tag == `swad26_50`, and the averaged state_dict ≠ the final state_dict.
- T3 exact window: averaging with any of the 13 snapshots missing gives rc 5. An extra snapshot outside the window is ignored, and its n_averaged is asserted == 13.
- T4 per-seed split parity: for seeds 56/57/58 × 3 folds, the pretrain step's holdout list == `ssl0150.split_holdout(…, seed)`, and seed 57's ≠ seed 58's. This would have caught defect (iii).
- T5 finite-only bootstrap: an injected degenerate draw (one-class resample) yields finite CI80/CI90 with no NaN. This would have caught defect (iv).
- T6 no CI95/NI: recursive key scan of results JSON plus a grep of stdout for `ci95`, `CI95`, `non-inferior`, `NI`.
- T7 inductive ensemble: the test score of night i is unchanged when other test nights are permuted or dropped.
- T8 hard rules: grep for builtin `hash(`, `rm `, `shutil.rmtree`, `os.remove`, `unlink`. No demographic/label/site/ICD columns enter the feature matrix (leak test with label-free synthetic embeddings).
- T9 no night_ids in any output npz/json.
- T10 write-once: re-running any step does not overwrite and is idempotent.
- T11 R5 array-compare harness on a synthetic encoder.

## 9. Hygiene (restated hard rules)
- No age/sex/BMI/race/label/site/ICD as features. Age-band groups are allowed only as AUROC strata/LambdaRank groups.
- No transductive full-folder reads. Z-scoring and rank references come from the fit set only. No night_ids in outputs.
- Seeding only via `default_rng([seed, j])` and fixed integers; never builtin `hash()`.
- No shared score arrays across folds or arms: one file per (arm, fold). Inner-CV, if any is ever added, is on training sites only (none needed: no selection).
- LAUNCH:
  - Every step runs under `ionice -c3 nice -n19`.
  - CPU steps: OMP/MKL ≤ 8, `CUDA_VISIBLE_DEVICES=""`.
  - GPU steps: `--device auto` with the VRAM estimate plus a 2 GB headroom guard.
- Never touch PGID 95817.
- python -B / PYTHONDONTWRITEBYTECODE=1. No rm of any kind (copy, never move). Existing packages (0150/0189b/0189c stage) are read-only.
- MD5SUMS last. ssh chunks ≤ 20 KB.

## 10. Open questions (defaults in bold)
- Q1 SWAD window:
  - **[26,50], 13 snapshots (LR ≤ ½ peak)**.
  - Alternatives: [20,50], all 16 saved snapshots (but it equals a 0189c grid point picked in 2/3 folds, so contaminated); [38,50], 7 snapshots (last 25%, SWA convention); a label-free plateau rule (first epoch where the 5-epoch relative drop in train NT-Xent is < 1%), per run.
- Q2 B3 status: **SECONDARY, gate reported but non-confirmatory**. Alternative: co-primary with both needing CI_low90 > 0.
- Q3 Seed 58 B1 retrain must reproduce the 0150 seed 58 final bitwise:
  - **yes, rc 7 otherwise**. Seeds 56/57 reproduced bitwise in 0189b.
  - Alternative: allow non-bitwise and keep A0 as same-run final, flagged.
- Q4 Gate population: **3-seed ensemble (Hongi GO) + descriptive seeds-57/58-only replication line**. Alternative: gate on seeds 57/58 only (independent of 0189c).
- Q5 Per-site class criterion: **point Δ_site > 0**. Alternative: CI_low80_site > 0.
- Q6 Queue: **CPU S0/S3-reused now; GPU S1 after 0192, before 0198**. Alternatives: after 0198, or concurrent with 0192 if ≥ 5.9 GB free.
- Q7 Re-use 0189b B1 seed 56/57 and B3 seed 56 snapshots: **yes, after R1/R3 parity**. Alternative: retrain all (+54 jobs, about +5.5 GPU-h).
- Q8 L1 head seed = encoder seed: **yes**.
- Q9 Fusion with F-B: **none in 0189d** (A0 is the F-B encoder; fusion is ill-defined).
- Q10 If R3 fails: **retrain B2 seed 56 (+18 jobs, ~1.8 GPU-h)**.

## 11. PENDING_HEAD
- P1 Server inventory, read-only:
  - 0189b `work/ckpt/B1/{F}/{enc}/seed56` (stage A) and `seed57` (stage B): `analysis_ep{026..050}.pt` + final.pt.
  - Same for `B3/…/seed56`, with md5 lists.
  - 0150 F-B `final.pt` + history for seeds 56/57/58.
- P2 Observed pretrain elapsed_s and peak VRAM from the 0189b logs, for the GPU-h estimate.
- P3 0189b embed time per encoder, for the CPU estimate.
- P4 Confirm the queue slot (Q6) and the free VRAM at slot time.
- P5 pins_run.json server md5 placeholders, filled by Head outside the package, no reseal (0189c pattern).
