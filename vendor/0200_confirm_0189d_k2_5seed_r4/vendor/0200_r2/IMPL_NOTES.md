# IMPL_NOTES — 0200_confirm_0189d_r1 (rnd 2026-11-05 UTC+8)

## Locked defaults (Q1–Q9)
Q1 head seed = encoder seed; Q2 ENSP = N/A (labelled descriptive-only); Q3 G_repro = re-ensemble from 0189d fits;
Q4 K2 fuse after seed-ensemble; Q5 2×4 threads; Q6 vs 0189d A1 descriptive only (`enters_verdict: false`, never a
verdict input); Q7 F-B/world from 0189d ROOT; Q8 no extra FINAL/B2 L3 cells; Q9 PhysioNet 13+13 estimate printed
(+ 1× SWAD-averaged enc size).

## Implementation decisions / interpretations of DESIGN
1. **comb_inductive** accepts te/fi shaped `[n,E]` or `[n,E,S]` (0189d style). A 0199-era `[:,:,None]` that assumed
   2-D only is not used; 3-D seed stacks pass through `core0150.branch_rank` unchanged.
2. **K2 fuse** uses `stats0200.fuse2` = `0.5*imp(a)+0.5*imp(b)` with NaN→0.5, applied **after** the seed-ensemble rB
   of K1 and of B3SWADxL3 (Q4). Per-fold score files `K2-s3__{F}.npz` store that fused rB.
3. **choose_k2** reads `CI_low80(ΔS0001(K2−K1))` from `contrasts["K2-K1"]["per_site_delta"]["S0001"]["ci80"][0]`
   (vendored contrast_ci80). Boundary: `delta_ssm >= -0.01` **and** `lo > 0` → K2; else K1. Unit-tested at the
   boundaries (including `delta == -0.01`).
4. **G_repro** re-ensembles A1-s56/57/58, A0-s3, A1-s3 from 0189d `work/fit` files; requires bitwise equality to
   `work/score/{tag}__{F}.npz` and SSM/auroc_age within 1e-12 of `score_0189d.json` (Q3 default; no L1 re-fit).
5. **G0** asserts every pins_run entry at load (`checked`); gate also eagerly checks all B2 swad + K1/FINAL emb paths.
6. **FB_NAN6:** F-B NaNs stay NaN; bootstrap uses impute_half. Fit mask is `usable & site≠F` (unusable never enter
   L2/L3 fit_ids).
7. **TRANSDUCTIVE** sensitivity = within-fold held-out percentile rank of K1 and B3 then 50/50; both verdict fields
   forced to `EXCLUDED (TRANSDUCTIVE)`; excluded from (i)–(iii).
8. **Output guard** strips CI95 / NI / non-inf / 97.5 / night id strings (rc 4). `keep()` strips 95-level keys,
   `p_one_sided`, helper verdicts from vendored contrast dicts before write.
9. **Feature / fuse-input guards:** clinical tokens banned from feature names; fuse inputs restricted to `rB` /
   `rB__fb`.
10. **Holm** is implemented in `stats0200` (carried from 0199 stats) but **not invoked** by 0200 scoring (DESIGN does
    not require it for this confirmation).
11. **make_pins** records **all** inputs as server-pin (no known-md5 asserts against package pins): 0189d artefacts
    are filled after DONE. Missing any B2 `swad26_50` → rc 5 before writing pins_run.
12. **Vendor** is byte-identical to sealed `/workspace/rnd/stage/0199_diag_0189_r1_r1/vendor` (67 files).
13. **Selftest** uses `LOTUS_0200_ENCS=weak_a0.1,strong_a0.1` (2 encs), all 3 seeds, ~94 nights; synth mirrors FB_NAN6,
    distinct emb md5s per cell, and G_repro score files built by the same ensemble 0200 uses.
14. **Runtime estimate (Q9)** is printed in `candidates_0200.json` / summary from `pins.json["physionet_estimate"]`
    (sealed-code assumptions; no 0189d results).

## Not done / out of scope
- No encoder training; no GPU; no ENSP embeds from ckpts; no L1 re-fit for G_repro; no FINAL×L3 / B2-final×L3 cells.

## fail1 (2026-11-05)
Gate IndexError on real uint8[N,5] site; fixed in r2. See ADDENDUM_2026-11-05_fail1_site_decode.md.
Synth world now matches real 0189d dtypes; ROOT override via ROOT_0200 / --root after fail1.
