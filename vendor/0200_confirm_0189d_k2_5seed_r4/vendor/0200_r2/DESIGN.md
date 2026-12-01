# 0200 confirm_0189d — PRE-REGISTRATION DESIGN draft (r1)

**Status: DRAFT awaiting Head LOCK. No code, no run, no seal until LOCK.**
**Pre-registration.** Written **2026-11-05 12:50 UTC+8**, BEFORE any 0189d result values exist (0189d still running;
box has no server data). No 0189d score/SSM/CI/verdict is read or inferred. Structure only from sealed stage
`/workspace/rnd/stage/0189d_swad_3seed_r1_r1/`. Seeds 56/57/58. CI80/CI90 only. Candidates named from earlier
0189c/0189e/0199c work → vs-F-B numbers will be OPTIMISTIC. No claim.

## 1. Purpose
Confirm, under a locked head-only CPU recipe on the 0189d 3-seed embeddings, two candidates:
- **K1** = SWAD26_50×L2 (fixed window ep26–50).
- **K2** = 50/50 fuse of K1 + B3-SWAD×L3 (inductive-rB average, = 0199c MAIN / 0189c FUSE_FB rule).

PRIMARY decision uses the 3-seed ensemble. References: F-B 3-seed REF, B1×L2 FINAL 3-seed, and K1 vs FINAL×L2.
Descriptive only: ENSP×L2 if computable (else N/A), LOO k* on I0002/S0001, a PhysioNet 13-encoder+13-head size/time
estimate. No training of encoders. No GPU.

## 2. Inputs (read-only; md5-pinned; make_pins after 0189d DONE → $TMPR/pins_run.json)
Server ROOT of 0189d: `/media/user/d/HONGYI/0189d_swad_3seed_r1` (below: `D=`).
| key | path (structure from sealed 0189d code) | role |
|---|---|---|
| world | `D/work/world_0189d.npz` | site/y/age/usable/ST/M (no ids written) |
| fb | `D/work/fb_0189d.npz` `rB__fb` | F-B REF (SSM 0.776075151363835) |
| score_0189d | `D/results/score_0189d.json` | G_repro JSON |
| fit/score A1,A0 | `D/work/fit/{A1,A0}__{F}__{enc}__s{s}.npz`, `D/work/score/{A1-s56,A1-s57,A1-s58,A0-s3,A1-s3}__{F}.npz` | G_repro |
| emb B1 SWAD / final | `D/work/emb/B1/{F}/{enc}/seed{s}_{swad26_50|final}.npy` | K1 / FINAL×L2 |
| emb B2 SWAD | `D/work/emb/B2/{F}/{enc}/seed{s}_swad26_50.npy` | B3-SWAD×L3 (= 0189d A3) |

Folds F∈{I0006,I0002,S0001}; 6 encoders; seeds s∈{56,57,58}. SSL holdout already baked into embeddings
(`ssl0150.split_holdout`, rng `default_rng([seed,150,sum(ord(F))])`). 0200 fits heads on `usable & site≠F` only.
**SWAD window LOCKED (=0189d):** epochs 26,28,…,50 (13), uniform, tag `swad26_50`. **No per-fold t0.** Print `fixed 26-50`.

## 3. Cell map (LOCKED candidates first)
| name | embedding | head | seeds | window print | role |
|---|---|---|---|---|---|
| **K1** | B1 `swad26_50` | L2 | 56/57/58 | fixed 26-50 | LOCKED candidate |
| **B3SWADxL3** | B2 `swad26_50` (= 0189d A3 / "real B3") | L3 | 56/57/58 | fixed 26-50 | K2 member |
| **K2** | ½·imp(rB K1) + ½·imp(rB B3SWADxL3) | — | ens | both members | LOCKED candidate |
| FINAL×L2 | B1 `final` | L2 | 56/57/58 | — | reference |
| F-B REF | `rB__fb` | — | (0150 3-seed) | — | comparator SSM 0.776075151363835 |
| ENSP×L2 | — | — | — | — | descriptive **N/A** (see §3.1) |
| A1-L1 / A0-L1 | (0189d fits, not re-fit) | L1 | as 0189d | fixed 26-50 / — | G_repro only |

### 3.1 B3-SWAD (sealed code; not a blocker)
0189d `ARMS["A3"]=("B2","swad26_50")`; embed writes `swad26_50` for every (B1|B2, F, enc, s). Snapshots ep026..050
exist; averaging already done. 0189d fits L1 only → 0200 fits L3. **K2 computable. No blocker.**

### 3.2 ENSP×L2 → N/A
0189d writes only `final`+`swad26_50` (no per-ep emb). Ckpts exist (702 embeds ≈6.6 h) but that is out of scope.
**Default N/A.** Q2.

## 4. Heads (CPU, deterministic, write-once)
- **L2** = sealed 0189e `fit_l2_eoa` / vendored `head0189b` L2 trajectory (final weights; same as 0189c L2).
- **L3** = vendored `head0189b.fit_ladder(..., "L34")["L3"]` (AUC-M, no EoA; = 0189e A2 L3).
- Constants: P4 τ=0.1, α=5.0, M_MIN=5, GATE_L=8, head0150 LR=1e-2 WD=1e-3 EPOCHS=200. Drift → rc 7.
- **Fit mask:** `usable & (site ≠ F)`. Scores on unusable nights stay NaN; bootstrap uses impute_half.
  FB_NAN6: the 6 F-B NaN nights stay NaN in every series (never enter fit_ids of an F-B-style path; for L2/L3 SSL
  heads they are already `usable=False`).
- **Head seed policy (LOCKED default, Q1):** head seed = encoder seed s. Each of the 18 members (6 enc × 3 seeds)
  is fit with `seed=s`. This matches 0189d / 0150 (`head_seed_equals_encoder_seed`).
- One write-once fit file per (cell, F, enc, s): `work/fit/{cell}__{F}__{enc}__s{s}.npz` with `te_score`, `fit_score`.

## 5. Scoring
- **Member score:** inductive `core0150.branch_rank` of te_score vs that member's own fit_score.
- **Seed-ensemble (PRIMARY):** stack 6 enc × 3 seeds → `branch_rank` mean-over-enc-then-seeds (= 0189d `ensemble`,
  18 members). Also report per-seed ensembles (6 enc × 1 seed) and mean±sd of the 3 per-seed SSMs.
- **K2 fuse:** after building seed-ensemble rB for K1 and for B3SWADxL3, `K2 = ½·imp(K1) + ½·imp(B3SWADxL3)` per fold
  (= 0199c MAIN). See Q4 for the alternative (fuse-then-ensemble).
- **Bootstrap:** paired within-site, `n_boot=2000`, seed `20261021`, impute_half, vendored metric. CI80 + CI90 only.
  Every 95-level key, helper verdict and p_one_sided stripped. No NI / non-inf anywhere (output guard rc 4).
- **Δ vs F-B:** for any series X, ΔSSM(X) = SSM(X) − SSM(F-B REF), with CI80/CI90 of that paired contrast.
  ΔS0001(X) = auroc_age_S0001(X) − auroc_age_S0001(F-B), with CI80/CI90.
- **Δ(K2−K1):** paired contrast of the two seed-ensemble series (same draws). ΔSSM(K2−K1) and ΔS0001(K2−K1) with CI80.

## 6. Verdicts (LOCKED now)
Let lo80, hi80 be CI_low80 / CI_high80 of ΔSSM(·) vs F-B seed-ensemble, and dS1 = ΔS0001(·) vs F-B.
- **(i) softgate (label "rule as relayed by Head"):** HOLD iff c1>0 OR c3>0, else KILL, where
  c1 = lo80 + 0.5·hi80, c3 = lo80 + dS1. Applied to K1 and to K2 (each vs F-B).
- **(ii) reference WIN:** WIN iff ΔSSM>0 AND lo80>0, else KILL. Printed for reference only; not the decision.
- **(iii) K2 vs K1 choice (PRIMARY decision among candidates):**
  choose **K2** iff ΔSSM(K2−K1) ≥ −0.01 AND CI_low80(ΔS0001(K2−K1)) > 0; else choose **K1**.
  Both sides of the AND use the K2−K1 paired contrast (not vs F-B). The vs-F-B HOLD/KILL of the chosen cell is still
  reported.
- **TRANSDUCTIVE sensitivity:** within-fold held-out-rank versions of K2 (and optionally K1) are labelled
  TRANSDUCTIVE, carry `EXCLUDED (TRANSDUCTIVE)` in both verdict fields, and never enter (i)–(iii).

## 7. Gates (rc 7; nothing downstream on failure)
- **G0:** every input md5 == pins_run.json (known pins asserted by make_pins; server-pin recorded).
- **G-ref:** F-B SSM == 0.776075151363835 (tol 1e-12) and per-site values == pins; NaN count 6, all unusable.
- **G_window:** every consumed SWAD embedding path tag == `swad26_50`; printed window == `fixed 26-50`.
- **G_repro (0189d own rows):** re-ensemble A1-s56 / A1-s57 / A1-s58 / A0-s3 / A1-s3 from 0189d `work/fit` files;
  rB bitwise == `work/score/{...}__F.npz`; SSM / auroc_age within 1e-12 of `score_0189d.json`. Proves 0200 reads the
  same fits 0189d scored. (Default = re-ensemble only; Q3 for also re-fitting L1.)
- **G_head:** L2/L3 constants match pins; fit files write-once; te_score length == site size; finite on usable nights.

## 8. Analyses beyond the gate
- Per candidate: SSM, I0006, I0002, S0001, Δ vs F-B (CI80/CI90), ΔS0001 (CI80/CI90), c1, c3, softgate HOLD/KILL,
  reference WIN/KILL; per-seed values + mean±sd; t0/window column.
- Contrasts: K1−FINAL×L2, K2−K1, K1−F-B, K2−F-B (all paired, same draws).
- LOO / greedy / exhaustive k* on I0002 and S0001 for K1 and K2 vs F-B (= 0199 A2/B3 recipe; cap 60; k=0 if Δ≤0).
- Feature / input guard: no age/sex/BMI/race/label/site/ICD column enters any feature set (age only as auroc_age
  matching). Fuse inputs = inductive rB keys only. No-transductive guard as 0199c.

## 9. Constraints (hard rules)
- CPU only (`CUDA_VISIBLE_DEVICES=""`), `ionice -c3 nice -n19`, ≤ 2 workers × 4 threads (≤ 8). python -B.
- Fresh ROOT `/media/user/d/HONGYI/0200_confirm_0189d_r1` (must NOT pre-exist; rc 4). TMPDIR under
  `/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1`. Write-once (`open 'x'`, rc 4). No rm / mv / overwrite.
- No shared score arrays across folds. `default_rng([seed, j])` only; never `hash()`. No night_ids in outputs
  (`nid_md5` only). No CI95 / NI. PGID 95817 untouched. Read-only on 0189d / 0189c / 0150 roots.
- Never edit any sealed stage. 0189d ROOT is read-only.

## 10. Runtime / size (from sealed 0189d/0150 code; no 0189d results)
Assumptions: embed ≈34 s/file (pins_A1) over ~1051 nights OMP4; encoder+proj **188,048 params** ≈0.72 MB f32
(ssl0150); L2/L3 GSRAP ≪ encoder (GATE_L=8 → ~2k gate params; budget ≤5 KB/head); fit 5–15 s/member.

| step | count | 1 worker | 2×4 thr |
|---|---|---|---|
| make_pins | ~400 files | 2–5 min | — |
| L2 fits (K1+FINAL) | 108 | 15–30 min | 8–15 min |
| L3 fits (B3SWAD) | 54 | 8–15 min | 4–8 min |
| score+boot+LOO | ~10 series | 5–10 min | — |
| **Total** | | **30–60 min** | **20–40 min** |

**PhysioNet 13 enc + 13 heads** (one SWAD snapshot each): size 13×0.72 + 13×≤0.005 ≈ **9.4 MB** f32
(~19 MB if f64 heads). Per-night: 13×(34/1051) ≈ **0.42 s** embed CPU OMP4 + <10 ms heads (ssl0150 batch 512; no AMP).

## 11. Selftest plan (synthetic; no 0189d results)
- Synth world with B1/B2 `final` + `swad26_50` embeddings, L2/L3 fits, fake 0189d fit/score files for G_repro.
- Fuse arithmetic bitwise; verdict truth table (i)/(ii)/(iii); TRANSDUCTIVE exclusion; t0 `fixed 26-50` printed;
  output grep CI95/NI/night ids; feature / no-transductive guards; rc 4 (ROOT exists, write-once); rc 7 (pins_run,
  G0, G-ref, G_repro, G_window); LOO k*=0 when Δ≤0; py310/numpy 1.25.2 smoke.

## 12. Outputs (ROOT)
`results/gates_0200.json`, `candidates_0200.json`, `loo_0200.json`, `summary_0200.md/.txt` (disclosure first line),
`work/fit/`, `work/score/`, `MD5SUMS_0200` (last).

## 13. Open questions (defaults)
| # | question | default |
|---|---|---|
| Q1 | Head seed = encoder seed, or fixed 56 (0189e A2 style)? | **encoder seed** (0189d convention) |
| Q2 | Compute ENSP×L2 from ckpts (≈6.6 h embeds) as descriptive? | **N/A / skip** |
| Q3 | G_repro: re-ensemble from 0189d fits only, or also re-fit L1 bitwise? | **re-ensemble from fits** |
| Q4 | K2: fuse after seed-ensemble (0199c), or fuse per-seed then ensemble? | **after seed-ensemble** |
| Q5 | Head-fit workers? | **2 × 4 threads** |
| Q6 | Also report K1/K2 vs 0189d A1 (L1 PRIMARY) as descriptive? | **yes, descriptive** |
| Q7 | F-B / world from 0189d ROOT, or 0189c copies (same REF)? | **0189d ROOT** |
| Q8 | Include FINAL×L3 / B2-final×L3 as extra descriptive? | **no** (keep scope to locked cells) |
| Q9 | PhysioNet estimate ship SWAD-averaged 1×enc or 13 snapshots? | **13+13 as asked**; also print 1×enc size |

## 14. Blockers
- **None for K1 / K2 computability** from the sealed 0189d layout (B3-SWAD embeddings for all 3 seeds exist by
  construction; 0200 fits L3).
- **Operational:** 0189d must be DONE (embed + heads + score sealed) before make_pins. If any
  `seed{s}_swad26_50.npy` under B2 is missing at make_pins → rc 5 STOP (no silent fallback, no weight-average
  inside 0200 unless Head unlocks Q2-style extra embed).
