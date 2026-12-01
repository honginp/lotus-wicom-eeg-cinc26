# NOTE_FOR_HEAD — 0200 confirm 0189d, K2 5-seed extension r4

Owner GO of 2026-11-27 19:28 Asia/Shanghai (UTC+8), via Radar 2 and confirmed in Head DM, was reported by Head: continue the official K2 5-seed path through a sealed-package correction. That GO was not independently witnessed in the RnD chat. This is not a new scientific design. MemoryMax stays 24 GiB (`25769803776` bytes), swap stays 0, and the 64 MiB gate is not lowered.

Sealed r3 is left untouched at `/workspace/rnd/exp/0200_confirm_0189d_k2_5seed_r3` (MD5SUMS `211cff7ed19a9dd2114bb534453c090c`). Sealed r2 is also left untouched at `/workspace/rnd/exp/0200_confirm_0189d_k2_5seed_r2` (MD5SUMS `9d4e83ed0171af003743bb381e096880`). This r4 tree is a new package. `LAUNCH_AUTHORIZED` stays false. Official launch still needs `HEAD_K25_LAUNCH_GO=1` after ACCEPT. RnD does not launch, SSH, or write an official ROOT.

The scientific recipe is unchanged from r2 and r3: seeds 59 and 60 only for new work, reuse official 56/57/58, Q4 after the ensemble, official median of five SSMs, exploratory mean5, official POOL_0200, official world decode, D150 nights, and the ROOT_0189D write pin to ROOT A. Pool cache remains `(traj, fold, seed)`.

## What r4 fixes

Head independently verified a terminal failure of official unit `k25-phase-a-r3-20261127` at 2026-11-28 05:33:18 +0600 (07:33:18 Asia/Shanghai). Result=exit-code, ExecMainStatus=6. Not OOM. MemoryMax 25769803776, swap 0. Journal CPU consumed 10h 56min 33s. Failure memo: `/workspace/rnd/exp/_head_checks/FAIL_K25_PHASEA_R3_20261128_HEAD/FAIL.md` md5 `bc4cc6c1767ba5a479e1e0ad2c6c1ec9`. Log: `/media/user/d/HONGYI/0189d_swad_s59s60_r1/launch_k25_phase_a.log`. After the last pretrain job (S0001 B2 strong_a1.0 seed 60 epoch 50/50) the log said: pretrain Phase A shard 0/1: 36 new jobs, 36 skipped (existing JSON) on cuda; then `REFUSED: heads are CPU only: CUDA_VISIBLE_DEVICES must be "" (got '0')`; `STOP: phase a rc 6`. No Phase A done line. No Phase B unit. ROOT B is absent. The failed r2 unit was left failed and was not touched.

Official Phase A is GPU pretrain then CPU embed (144 npy). r3 `LAUNCH.sh --phase a --device cuda` required `CUDA_VISIBLE_DEVICES` to be the single GPU index and ran one process: `python -B run_k25.py phase-a --device cuda`. `cmd_phase_a` ran pretrain then, on rc 0, called `embed_k25.cmd_embed` in the same process and env. `cmd_embed` called `check_cpu_env()`, which refuses rc 6 unless `CUDA_VISIBLE_DEVICES` is exactly empty. The refuse string said "heads" but the call site was Phase A embed. `LAUNCH.sh` already had `py_cpu` (clears CUDA) for probe and Phase B, but the GPU Phase A path never switched to it after pretrain. The r3 selftest used a CPU/fake path and missed GPU-pretrain then CPU-embed in one launch.

r4 keeps r3 unedited. After pretrain returns 0, official embed runs with `CUDA_VISIBLE_DEVICES=""`. `LAUNCH.sh` GPU Phase A now runs `run_k25.py pretrain --device cuda` with the single GPU index, then `py_cpu embed` (CUDA cleared) in a new process. `run_k25.py phase-a` also isolates embed the same way, so a leftover one-process call cannot inherit the GPU index. `check_cpu_env` is still shared and now takes the CPU step name, so embed refuses as "embed is CPU only" and Phase B fit refuses as "heads is CPU only". Embed always checks this, including under selftest. Selftest `t_gpu_pretrain_then_cpu_embed` reproduces the r3 rc 6 refuse when embed sees CUDA `0`, then runs `LAUNCH.sh --phase a --device cuda` with that same index and asserts rc 0, a Phase A done line, 144 npy, unchanged pretrain JSON and checkpoints, and no ROOT B.

Do not restart units `k25-phase-a-r3-20261127` or `k25-phase-a-20261127`. After ACCEPT, Head launches a new named unit (not `--scope`, not those failed units).

## Resume contract for ROOT A

Resume the existing official ROOT A `/media/user/d/HONGYI/0189d_swad_s59s60_r1`. Head independently verified this state after the r3 failure:

- 72/72 pretrain JSON, all `status=done`, all `window_snapshots=13` (36 B1 skipped as existing JSON, 36 new B2, including the last job S0001 B2 strong_a1.0 seed 60).
- 72/72 `final.pt`; each of 72 ckpt dirs has the 13 SWAD `analysis_ep026`–`analysis_ep050.pt` files.
- `work/emb` absent, 0 npy, `embed_k25.json` absent — embed never started.

r4 must:

- Not refuse just because ROOT A already exists.
- Not recreate ROOT A, and not delete or rewrite finished B1 or B2 JSON or checkpoints.
- Skip any pretrain JSON that already exists, so the completed 72 jobs are not rerun.
- After pretrain returns 0, run official embed with `CUDA_VISIBLE_DEVICES=""`; embed workers must not see CUDA.
- Leave an existing `device_guard_k25_shard_*.json` in place if it is already there (write-once).
- Append to `launch_k25_phase_a.log` if that log already exists.

A limited `--probe` is allowed while ROOT A exists. It writes nothing, prints a resume inventory, and still uses the r2 clearance rule: preflight rc 0, then the wrapper exits 3. Do not treat exit 3 alone as a pass. Probe still refuses if ROOT B already exists, because Phase B is write-once and must not start until Phase A is actually complete.

LAUNCH.sh still does not auto-chain Phase A into Phase B. Do not create or start Phase B / ROOT B on the Phase A launch. Phase B stays `/media/user/d/HONGYI/0200_confirm_0189d_k2_5seed_r2` (Head may override) and is started only after Phase A has finished.

Do not write the locked trees `/media/user/d/HONGYI/0189d_swad_3seed_r1`, `/media/user/d/HONGYI/0200_confirm_0189d_r1_r2`, or pins_run md5 `ca2f70a4fa7e2a4f20b190dfb8f8b228`.

Selftest `t_resume_root_a_skips_b1` still covers a 36-B1 / 0-B2 resume. `t_gpu_pretrain_then_cpu_embed` covers the current official state: 72/72 pretrain complete, embed not started, GPU-then-CPU in one Phase A launch.

## What stays as in r2 and r3

Vendor 0189d (`34c69eb925237a3f701b795643570bf7`) and vendor 0200 r2 (`0b7fac5f9fc2e953cab4d3e33af8b8d6`) are still byte copies and were not edited. Locked DESIGN, pins, lotus_metric, reuse-108 / rc 5, Q4, official median-of-five, exploratory mean5, official `device_guard`, official `POOL_0200` (no silent vendor fallback), official world/`md5_text`, and the r3 pool cache key `(traj, fold, seed)` stay as specified.

Production `max_rounds` must still be the official `None`, not the except-fallback 4, as in the r2 ACCEPT notes. This revision does not change that contract.

Proposed ROOT B and TMPR keep the r2 suffix accepted earlier:

- ROOT A (resume): `/media/user/d/HONGYI/0189d_swad_s59s60_r1`
- ROOT B (not created by Phase A): `/media/user/d/HONGYI/0200_confirm_0189d_k2_5seed_r2`
- TMPR: `/media/user/d/HONGYI/tmp/0200_confirm_0189d_k2_5seed_r2`

Commands are in `docs/HEAD_COMMANDS.sh`. Official entry is `bash LAUNCH.sh`. Python entry is `python -B run_k25.py`. Official GPU Phase A is `pretrain` then `embed`, not one `phase-a` process under CUDA.
