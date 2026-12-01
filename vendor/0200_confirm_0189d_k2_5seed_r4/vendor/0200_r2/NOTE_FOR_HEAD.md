# NOTE_FOR_HEAD -- 0200_confirm_0189d_r1_r2 (fail1 site-decode fix; 2026-11-05 UTC+8)

| item | value |
|---|---|
| Package | `0200_confirm_0189d_r1_r2` (/workspace/rnd/stage/0200_confirm_0189d_r1_r2/) |
| DESIGN LOCKED | `08045d0340928412ec62a0071201ba3b` (do not edit) |
| pins_design LOCKED | `a7424aedf6ac8d986741d29f51746ecf` (do not edit) |
| ROOT default | `/media/user/d/HONGYI/0200_confirm_0189d_r1` (occupied after fail1) |
| ROOT after fail1 | `/media/user/d/HONGYI/0200_confirm_0189d_r1_r2` via `--root` / `ROOT_0200` |
| TMPR | `/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1` (reuse pins_run if pins.json unchanged) |
| PY | `/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python` |
| Inputs (read-only) | D = `/media/user/d/HONGYI/0189d_swad_3seed_r1` (0189d DONE) |

- CPU only (`CUDA_VISIBLE_DEVICES=""`), `ionice -c3 nice -n19`, 2 workers x 4 threads. 0 GPU-h.
- Never touches PGID 95817; never `rm` / `mv` / overwrite; never edits sealed stages / other ROOTs.
- Prerequisite: 0189d DONE. Missing B2 `swad26_50` -> make_pins rc 5 STOP.
- See `ADDENDUM_2026-11-05_fail1_site_decode.md` for the gate IndexError root cause + fix.

## 1. Transfer
- Top-level files <= 15 KB except locked DESIGN.md / pins_design.json.
- `vendor/` = byte copy of sealed 0199 vendor. Verify: `cd <pkg> && md5sum -c MD5SUMS`.

## 2. venv
`$PY -c "import sys,numpy,torch;print(sys.version.split()[0],numpy.__version__,torch.__version__)"`
-> 3.10.12, numpy 1.25.2, torch CPU (pandas for score_pool).

## 3. TMP
```
mkdir -p /media/user/d/HONGYI/tmp/0200_confirm_0189d_r1/tmp
export TMPDIR=/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1/tmp
```

## 4. make_pins (once after 0189d DONE; skip if reusing fail1 pins_run)
```
cd <pkg> && env CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 ionice -c3 nice -n19 $PY -B make_pins0200.py
```
- rc 5 = missing B2 swad (or other input). rc 4 = pins_run exists (write-once).
- pins_run embeds input root **D** only (not output ROOT). Re-run only if new TMPR or pins.json changed.

## 5. Probe / 6. Launch (fresh ROOT; first attempt)
```
bash LAUNCH.sh --probe          # exit 3; ROOT must be absent
setsid nohup bash LAUNCH.sh > $TMPR/launch_0200.out 2>&1 &
```
- Budget ~60 min wall. rc: 0 OK; 2 guard; 3 probe/md5; 4 ROOT/write-once/output guard; 5 missing input; 7 pins/G0/gate FAIL.

## 7. Expected outputs
`results/gates_0200.json`, `candidates_0200.json`, `loo_0200.json`, `summary_0200.md/.txt`,
`work/fit/*.npz` (162), `work/score/*.npz`, `MD5SUMS_0200` last.

## Sanity
F-B REF SSM 0.776075151363835 / I0006 0.741339 / I0002 0.810811 / S0001 0.529707; FB_NAN6=6;
window `fixed 26-50`; TRANSDUCTIVE excluded; Q6 enters_verdict=false.

## Relaunch after fail1 (REQUIRED on server now)

Failed ROOT `/media/user/d/HONGYI/0200_confirm_0189d_r1` exists (launch_0200.log only); preflight rc4 if reused.
**Never delete.** Archive with `cp -a`, launch into a **new** ROOT. rc4 write-once guard unchanged.

```bash
# Install package 0200_confirm_0189d_r1_r2; cd <pkg_r2>; md5sum -c MD5SUMS

cp -a /media/user/d/HONGYI/0200_confirm_0189d_r1 \
      /media/user/d/HONGYI/0200_confirm_0189d_r1_fail1

export TMPR=/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1
mkdir -p "$TMPR/tmp"; export TMPDIR="$TMPR/tmp"
# Reuse existing $TMPR/pins_run.json (D + pins.json unchanged). If absent / pins.json changed:
#   env CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 ionice -c3 nice -n19 $PY -B make_pins0200.py
# New TMPR instead: export TMPR_0200=.../tmp/0200_confirm_0189d_r1_r2 ; mkdir; re-run make_pins there.

export ROOT_0200=/media/user/d/HONGYI/0200_confirm_0189d_r1_r2
bash LAUNCH.sh --probe
# expect: preflight OK; ROOT absent=True; exit 3

setsid nohup bash LAUNCH.sh --root /media/user/d/HONGYI/0200_confirm_0189d_r1_r2 \
  > "$TMPR/launch_0200_r2.out" 2>&1 &
```

Overrides: `ROOT_0200` / `TMPR_0200` or `--root PATH` / `--tmpr PATH`. Default pins.json `root_0200` stays the
fail1 path; overrides pick the new ROOT without editing DESIGN/pins_design.
