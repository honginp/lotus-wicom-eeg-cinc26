# 0189d_swad_3seed_r1 — ADDENDUM A1 (build clarifications to the LOCKED DESIGN r1)

**Status: A1 draft for Head LOCK.** DESIGN.md (md5 eed8ffa858039c33fa3e39af7d3aedb6) and pins.json
(md5 1638222b19f8e67cd12e2d7246999adb) are LOCKED and unchanged. Written 2026-11-05 UTC+8. A1 changes nothing in
the arms, the PRIMARY (A1 = B1-SWAD[26,50] × L1 vs F-B 0.776075151363835), the gate (WIN iff Δ>0 and CI80_low>0),
CI80/CI90 only, or the verdict wording. Where A1 and DESIGN differ, A1 wins only on the points listed here. Machine
pins: `pins_A1.json`. MD5SUMS is written only after Head LOCKs A1 (sealing = one command, see NOTE_FOR_HEAD.md).
Still blind to 0189b results: no 0189b `results/*` or score value was read.

## A1.1 Reuse inventory (Head P1)
- 0 missing. B1 s56, B1 s57 and B3 s56 each have 18 final.pt + 234 snapshots (ep026..050); 0150 has 54 finals plus 9
  results JSONs with per-job loss history. Extra ep020/022/024 snapshots exist and are ignored (A1.3).
- `manifest/reuse_01..05.md5` (837 files, md5sum format, keys `ROOT_B/…` and `D150/…`) are built from Head's
  read-only inventory (`inventory.tsv` md5 985b91af736fa280fc2a3d89162cc90b) by `make_pins_A1.py`. Part md5s are pinned
  in `pins_A1.json`. The 18 wrong-split B1 s58 files of 0189b are excluded (never read).
- The P1 manifest proves the reused files are the inventoried ones. It never decides parity (A1.2).

## A1.2 Parity is tensor-level (replaces "final md5 ==" in DESIGN §5 R1–R3)
- File md5 differs in every cell (each pickle carries its own metadata), so file md5 can never prove parity.
- A pair passes only if the enc/proj/aux key sets, shapes and dtypes are equal and every tensor is `torch.equal`. The
  sha256 over sorted keys (name|dtype|shape|bytes) must also be equal, which also catches -0.0 and NaN payloads.
  Max|Δ| and the top differing keys are reported.
- Loss-history parity is checked over epoch, steps, train_loss and holdout_ntxent. R3 (0189b B2 vs B3 stage runs, which
  have no holdout loss) uses epoch, steps and train_loss only. The 0150 history in each final.pt must equal its
  results JSON job history (rc 7).
- **Startup sanity (preflight, before anything else):** the 0189b B1 s56 final for (I0006, first encoder) must be
  tensor-EXACT vs 0150. Otherwise rc 7.
- **R1 and R3 failure → rc 9 (Q10 pattern), not rc 7.** `PARITY_FLAGS_reuse.txt` gets PARITY_B1S56 / B1S57 / B2S56 =
  PASS|FAIL, nothing GPU starts, and Head relaunches with `--resume --retrain <failed cells>`. Opting in for a passed
  cell → rc 2.
- **R2 B1 s58 gate (Hongi):**

  | verdict | condition | rc / action |
  |---|---|---|
  | EXACT | every cell exact | 0 |
  | PASS_TOL | every cell has max\|Δ\| ≤ 1e-5 over all tensors and losses, keys, shapes, epochs and split equal, AND every R1 cell exact | rc 10 STOP + `parity_b1_0189d.json` / `PARITY_FLAGS_b1.txt`; relaunch with `--resume --accept-pass-tol` |
  | FAIL | anything else, or any R1 cell inexact | rc 7 |

  The gate finishes before any B2 job starts.
- The parity report also carries the count of "does not have a deterministic implementation" warnings, captured per
  job and grepped from the job logs.

## A1.3 SWAD window: explicit list
- New runs write snapshots exactly at ep 26, 28, …, 50 (13), not 20..50 as in DESIGN §6 S1. The extra 3 files per run
  would never be consumed.
- Averaging takes the explicit epoch list 26..50. If any of the 13 is missing → rc 5. Files outside the list
  (ep020/022/024, strays) are ignored. The code never globs or counts files.
- Each snapshot's ep, seed and enc must match (rc 7). R6 checks keys and shapes vs `build_models` (rc 7). The running
  mean is the same arithmetic as `ssl0189b.average_encoder_window`, and the selftest proves equality on [26,50].
- B3 for A3 = the B2 run (B2 objective + snapshots) + SWAD[26,50]. The heads for A1/A3 read `swad26_50` (T2).

## A1.4 Embeddings
- All 216 consumed embeddings are computed fresh by 0189d, plus 3 R5b files.
- A0 s56/s57 and A2 s56 are then array-compared with the 0189b files (R5 identities) instead of being copied: +54
  CPU embeds vs DESIGN §6, for a real code-path check.
- Embedding runs on CPU only with `CUDA_VISIBLE_DEVICES=""`, OMP/MKL 4 × ≤2 workers.

## A1.5 GPU steps, queue and scheduler (Hongi STEER #3 / #5)
- Order:
  1. `pretrain_b1`: B1 s58, 18 jobs, one at a time.
  2. `parity_b1` gate.
  3. `pretrain_b2`: B2 s57/s58, 36 jobs, plus opt-in B2 s56 (18).
- **Default `--queue-mode concurrent`:** runs next to other projects' GPU jobs (0190 now, later 0192) as long as VRAM
  fits. `--queue-mode serial` is kept as an option: 1 job at a time, refused (rc 6) if another GPU compute process
  exists.
- **Scheduler** (`sched0189d.py`):
  - One subprocess per job. Cap `--max-concurrent` (B2 default 2, allowed 1..2 because of 4 CPU threads × 2 ≤ 8; B1
    always 1).
  - **Free-VRAM guard:** a job starts only if nvidia-smi free VRAM on the chosen GPU is ≥ 4096 MiB. If not, it waits
    `--poll-s` (60 s) and re-checks before each start.
  - After a start it waits `--start-gap-s` (90 s) so the new job's allocation is visible before the next check.
  - It never preempts or signals any process (PGID 95817 untouched).
  - A failed job stops new starts. Running jobs finish, and rc = the first failure.
- **Device:** `devcheck` (read-only nvidia-smi) picks the GPU with the most free VRAM if free ≥ 4096 MiB
  (= 1 × (1536 cap + 512 context) + 2048 headroom). Otherwise CPU fallback, or rc 6 with `--no-cpu-fallback`.
  - B1 on CPU is refused unless `--allow-cpu-b1`, since it cannot be bit-exact vs the GPU-trained 0150.
  - In-job `device_guard(min_free 1300, cap 1536 MiB)` is the same as 0189b.
- **Per job (disjoint paths):**
  - log `results/logs/<job>_aK.log`; TMPDIR `$TMPR/jobs/<job>_aK`
  - ckpt dir `work/ckpt/<traj>/<F>/<enc>/seed<s>`; job JSON `results/pretrain/<job>.json`
  - start record `results/sched/<job>_aK.json`: free VRAM at start, other GPU processes, 0189d jobs already running
  - The job JSON holds peak VRAM (max_allocated / max_reserved), elapsed, the env (A1.7), the nondeterministic-warning
    count, the split (n_pool, n_holdout, holdout md5) and 13 window snapshots.
  - No shared arrays. Seeds come only from `default_rng([seed, …])` / `torch.Generator(step_seed)` inside the vendored
    code.
- **Resume:** an interrupted job resumes from its own resume checkpoints (vendored). Finished jobs (job JSON present)
  are skipped. Write-once everywhere. The selftest interrupted a B2 job mid-run and resumed it to 13 snapshots.
- **Revised estimates** (Head P2/P3: 17.7 min per B2 job, B1 s58 ~1.07 h):

  | mode | B1 s58 | B2 s57+s58 | GPU wall |
  |---|---|---|---|
  | serial | 1.07 h | 10.6 h | **11.7 h** |
  | concurrent, cap 2 | 1.07–1.1 h | 5.3 h (no slowdown) to 8.5 h (×1.6 SM contention with 0190 and each other) | **6.4–9.6 h** |

  - +5.3 GPU-h serial / +2.7–4.3 h wall concurrent if R3 fails and B2 s56 is retrained.
  - VRAM per job ~1.0–1.2 GB (0150: ~1192 MiB).
  - Embed: 219 files × ~34 s ≈ 2.1 h on 1 worker, ≈ 1.1 h on 2. Heads and score < 1 h (CPU).

## A1.6 rc codes

| rc | meaning |
|---|---|
| 0 | ok |
| 2 | guard / argument / opt-in misuse |
| 3 | `--probe` / package md5 |
| 4 | ROOT exists without `--resume` / output guard (write-once, 95 %/NI strings, night ids) |
| 5 | missing input, including a SWAD window snapshot |
| 6 | GPU unavailable with `--no-cpu-fallback` / serial mode not exclusive / B1 on CPU without `--allow-cpu-b1` |
| 7 | lineage or parity FAIL |
| 9 | reuse parity STOP (relaunch `--resume --retrain …`) |
| 10 | B1 s58 PASS_TOL STOP (relaunch `--resume --accept-pass-tol`) |

## A1.7 Determinism audit (Radar 2 + Head ruling)

| item | 0150 (F-B reference) | 0189b | 0189d | where |
|---|---|---|---|---|
| use_deterministic_algorithms | True, warn_only=True | same (device_guard only when cuda) | same; device_guard always (as run_0150) | ssl0150.py:224; run0189b.py:228–231; run_0150.py:271 |
| cudnn.deterministic / benchmark | True / False | same | same | ssl0150.py:222–223 |
| CUBLAS_WORKSPACE_CONFIG | setdefault ":4096:8"; 0150 launch did NOT export it | LAUNCH exported ":4096:8" | **not exported**: 0150 setdefault behaviour; inherited and active value logged per job | ssl0150.py:30; ssl0189b.py:23; 0150 LAUNCH_0150.md:59–61, common_0150_partB_r2.sh:6–8; 0189b LAUNCH.sh:65 |
| matmul.allow_tf32 / cudnn.allow_tf32 | not set → torch 2.0.1 defaults False / True | same | same (logged) | grep: no allow_tf32 in vendored code |
| AMP / DataLoader / scatter_add / index_add | none | none | none (amp False logged) | grep |
| RNG | manual_seed(init_seed); per-step torch.Generator(step_seed); holdout generator 987654+r | same | same (vendored, byte copy) | ssl0150.py:78, 315–316, 369; ssl0189b.py:233 |
| CUDA_MODULE_LOADING | LAZY (exported) | — | LAZY (exported) | common_0150_partB_r2.sh |
| threads | OMP 4 | OMP 4 | OMP/MKL/OpenBLAS/NumExpr 4 per process | |

- **Concurrency conclusion:** with these flags and no MPS, sharing the GPU (0150 itself ran next to a ~20 GB ECG
  process) changes timing, not kernel choice or reduction order, so bits should not change.
- **Residual risks:**
  - Near-full VRAM can force a cuDNN workspace-OOM algorithm fallback. The 4096 MiB start guard and the 1536 MiB
    per-process cap mitigate this.
  - An MPS SM limit. MPS status is logged per job.
- The B1 s58 flags must equal 0150's exactly, so no extra flag is added and TF32 is not changed. The startup sanity
  (A1.2) and R1 confirm 0189b reproduced 0150 bit-exactly.
- Logged per job: torch, CUDA, cuDNN, driver, GPU name, SM count, compute mode, MPS daemon, both allow_tf32, AMP,
  deterministic flags, CUBLAS active value, other GPU processes.

## A1.8 Other clarifications
- **pins_run (server values):** `torch_version_0150` must equal the running torch (preflight).
- **Selftest knobs:** `LOTUS_0189D_ENCS / NBOOT / MAX_ROUNDS / FAKEJOB`, `NVSMI_0189D` exist only with
  `LOTUS_0189D_SELFTEST=1`. They are refused otherwise (rc 2).
- **Selftests** cover T1–T11 plus:
  - R1/R3 rc 9 + opt-in; PASS_TOL rc 10 + `--accept-pass-tol`; FAIL rc 7
  - VRAM guard (mock nvidia-smi 3000 → wait, 8000 → start), cap 2 / 1 / 3 → rc 2, serial refusal, disjoint per-job
    paths
  - resume and rc 4 rerun, leak test
