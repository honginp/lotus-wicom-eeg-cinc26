# 0189d — NOTE FOR HEAD (build r1, 2026-11-05 UTC+8)

## Status
- Built and selftested on the box (CPU, synthetic). **Unsealed:** no MD5SUMS until Head LOCKs ADDENDUM_A1.md.
- Head decisions requested:
  1. LOCK A1 (md5 in the report) + pins_A1.json.
  2. Copy `pins_run.TEMPLATE.json` to `pins_run.json` and confirm `torch_version_0150`.
  3. Launch.

## Seal (one command, after A1 LOCK; run in the stage dir)
    cd /workspace/rnd/stage/0189d_swad_3seed_r1_r1 && find . -type f ! -name MD5SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs md5sum > MD5SUMS

## Launch (server)
    mkdir -p /media/user/d/HONGYI/tmp/0189d_swad_3seed_r1/tmp && export TMPDIR=/media/user/d/HONGYI/tmp/0189d_swad_3seed_r1/tmp
    cp pins_run.TEMPLATE.json $TMPDIR/../pins_run.json   # then fill it
    bash LAUNCH.sh --probe                         # rc 3, writes nothing
    bash LAUNCH.sh --workers 2                     # default: concurrent, B2 cap 2, VRAM start guard 4096 MiB

Variants:
- `--queue-mode serial`
- `--max-concurrent 1`
- `--no-cpu-fallback`
- `--stop-after STEP`

Stops:
- **rc 9** (R1/R3 parity): read `results/PARITY_FLAGS_reuse.txt`, then relaunch with
  `--resume --retrain B2S56` (or `B1S56` / `B1S57`).
- **rc 10** (B1 s58 PASS_TOL): read `results/parity_b1_0189d.json`, then relaunch with `--resume --accept-pass-tol`.
- **rc 7:** stop and report.

## Deviations from DESIGN r1 (all in A1)
1. Parity is tensor + sha256 + history, not file md5 (A1.2).
2. PASS_TOL path rc 10 (Hongi).
3. R1/R3 failure → rc 9 + opt-in (Q10 pattern).
4. New runs write snapshots 26..50 only, not 20..50 (A1.3).
5. A0 s56/57 and A2 s56 are embedded fresh and array-checked vs 0189b (R5) instead of copied (+54 CPU embeds).
6. Default concurrent scheduler with the 4096 MiB start guard; B2 cap 2, not 3 (DESIGN §7 said 3).
7. GPU-h re-estimated from P2: 11.7 serial, 6.4–9.6 h wall concurrent (DESIGN §7: 5.5–6.6 GPU-h).
8. CUBLAS not exported (Head ruling); CUDA_MODULE_LOADING=LAZY as in 0150.

## Open / blocked
- **Server values:** `torch_version_0150` is prefilled "2.0.1+cu117" (LAUNCH_0150.md:11). Head confirms it; nothing is PENDING.
- **Real-data risks the box cannot test:**
  - GPU bit-exactness of the B1 s58 retrain under concurrency (A1.7). This is the reason for the PASS_TOL path.
  - The real `load_world` / `load_blend` adapters, which are vendored 0189c/0189b code.
