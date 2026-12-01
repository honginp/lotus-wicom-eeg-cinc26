# vendor/ — sealed 0189d/0200 training source (no Challenge-data weights)

`locked=false`. This folder now holds a byte copy of the sealed K2 training and
inference **source** needed to retrain the locked recipe inside official
`train_model`. It does **not** contain already-trained Challenge-data
checkpoints, official ROOT harvest weights, or `world_0189d.npz`.

Copy tree (mode 444/555, do not edit):

- `vendor/0200_confirm_0189d_k2_5seed_r4/` — from `/workspace/rnd/exp/0200_confirm_0189d_k2_5seed_r4/`
  - sealed `MD5SUMS` md5 `437ef6eda66af908ac864cd870ed10ee`
  - `pins_k25.json` md5 `b94634b87e6633081c5316bbbb817c97`
  - vendor 0189d seal (as recorded in pins): `34c69eb925237a3f701b795643570bf7`
  - vendor 0200 r2 seal (as recorded in pins): `0b7fac5f9fc2e953cab4d3e33af8b8d6`

See `SOURCE_COPY.md` for the exclusion list (nested Lotus `artifacts/` /
SleepFM placeholders only).

What this draft still does not copy:

- Official small-set world (on rtx, do not invent locally):
  `/media/user/d/HONGYI/0189d_swad_3seed_r1/work/world_0189d.npz`
  pin `world_0189d.md5` = `ab75609f77ab54be9237318cbd02dc56`
- Official split pin and metric live in `pins/` (byte copies). The lock file
  at `/workspace/rnd/exp/_head_checks/LOCK_OFFICIAL_BASELINE_K2_5SEED_MEDIAN_SSM_20261128.md`
  remains unedited, mode 444.

The Challenge adapter (`k2_cinc_adapter.py`, called from `team_code.py`) trains
on the organizers' `data_folder` (3-site-complete, not LOSO) and writes artifacts
only to `model_folder`. A `SYNTHETIC_FIXTURE` / `SYNTHETIC_SMOKE_MODEL` path
exists for packaging smokes and cannot be used as the scored model.
