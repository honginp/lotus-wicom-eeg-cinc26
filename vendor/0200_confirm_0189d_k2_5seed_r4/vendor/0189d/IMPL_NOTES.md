# 0189d — implementation notes (rnd 2026-11-05 UTC+8)

## Modules
- `core0189d` — constants, roots, guards, write-once I/O + output guard, GPU queries (read-only).
- `sslw0189d` — vendored ssl0189b behind a 6-name core0189b stand-in; per-seed split; exact-window average; tensor
  parity.
- `lineage0189d` — P1 manifest, R1/R3/R2/R4.
- `pretrain0189d` — one GPU job, env/VRAM log, devcheck.
- `sched0189d` — concurrent scheduler + VRAM guard.
- `steps0189d` — prep/refgate/parity/embed.
- `fit0189d` — T1/R5 check_emb, L1 heads.
- `score0189d` — ensembles, bootstrap, contrasts, report.
- `run0189d` — CLI + preflight.
- `LAUNCH.sh`
- `synth0189d` / `selftest_0189d` / `selftest_e2e_0189d` — box selftests.
- `make_pins_A1.py` — manifest + pins_A1 from Head's inventory.

## Vendor and lineage
- `vendor/0167/**` is a byte copy of the 0189c vendor tree (= 0189b lineage).
- `vendor/0189b/ssl0189b.py` is a byte copy, md5 cd25a1bbdcc56df164a64586158286ee (= 0189b MD5SUMS).
- Every vendor md5 is pinned in pins_A1.json and checked in preflight. Vendored files over 20 KB are unmodified byte
  copies.

## Seeds and split
- Split = `ssl0150.split_holdout(use, F, seed)`, called inside the seed loop (run_0150.py:277); rng
  default_rng([seed, 150, sum(ord(F))]).
- Head seed = encoder seed. Bootstrap seed 20261021, n_boot 2000, finite-only percentiles, 95 % fields stripped
  before writing.

## Outputs
- Night ids are never written. The world npz stores site as uint8 bytes and ids only as an md5.
- Scores: one file per (arm-variant, fold) under `work/score/`. Fits: one file per (arm, fold, enc, seed) under
  `work/fit/`.
