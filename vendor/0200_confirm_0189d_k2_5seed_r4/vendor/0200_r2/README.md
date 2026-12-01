# 0200_confirm_0189d_r1

Pre-registered confirmation of two locked candidates on the 0189d 3-seed embeddings:

- **K1** = SWAD26_50 × L2 (fixed window ep26–50)
- **K2** = ½·imp(K1) + ½·imp(B3-SWAD×L3) after seed-ensemble (= 0199c MAIN)

DESIGN LOCKED `08045d0340928412ec62a0071201ba3b`; pins_design `a7424aedf6ac8d986741d29f51746ecf`. Do not edit those two files.

## Quick start (server)
1. Wait until 0189d ROOT is DONE.
2. `mkdir -p $TMPR/tmp && export TMPDIR=$TMPR/tmp` with TMPR=`/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1`.
3. `make_pins0200.py` once → `$TMPR/pins_run.json`.
4. `bash LAUNCH.sh --probe` then `bash LAUNCH.sh` (CPU, ionice -c3 nice -n19, 2×4).
5. Return `results/` + `MD5SUMS_0200`. See `NOTE_FOR_HEAD.md`.

## Package layout
`core0200.py` roots/guards/write-once; `inputs0200.py` cell map; `heads0200.py` L2/L3 + inductive ensemble;
`fit0200.py` / `score0200.py` / `steps0200.py` / `report0200.py` / `stats0200.py`; `make_pins0200.py`; `LAUNCH.sh`;
`vendor/` (= sealed 0199 metric); `synth0200.py` + `selftest0200.py` + `selftest_units0200.py` (box).

## Hard rules
CPU only; no rm/mv/overwrite; ROOT must not pre-exist (rc 4); B2 swad26_50 missing → rc 5; gate FAIL → rc 7;
no CI95 / NI / night_ids in outputs; PGID 95817 untouched; Q6 vs A1 descriptive only.

fail1 fix (2026-11-05): site uint8[N,5] decode; see ADDENDUM_2026-11-05_fail1_site_decode.md.
