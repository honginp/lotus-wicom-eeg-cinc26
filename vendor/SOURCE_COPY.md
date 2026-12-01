# Vendor source copy — unofficial K2 CinC draft

`locked=false`. Byte copies of sealed training/inference **source** only.
This file documents the copy. The copied tree itself is mode 444/555 and must not be edited.

Copied from (read-only, not edited):

- `/workspace/rnd/exp/0200_confirm_0189d_k2_5seed_r4/`
- sealed `MD5SUMS` md5 `437ef6eda66af908ac864cd870ed10ee`
- files copied: 187
- copy `MD5SUMS` md5 `437ef6eda66af908ac864cd870ed10ee` (matches the seal)
- `pins_k25.json` md5 `b94634b87e6633081c5316bbbb817c97`

## Included

All sealed Python modules, pin JSON, markdown notes, scripts, MD5SUMS, and the
nested vendor 0189d + 0200_r2 training/inference source needed to retrain
locked K2 (encoder SSL, night cache, L2/L3 heads, Q4 fuse).

## Excluded on purpose

No Challenge-data checkpoints, no official harvest weights, no `world_0189d.npz`,
no official ROOT A/B artifacts, no `.pt` / `.npz` / `.npy` weight files
(none were present in the sealed source tree). Also excluded the nested
Lotus `artifacts/` trees (SleepFM checkpoint placeholders and vendored
SleepFM-clinical docs/models). Official K2 does not use an external SleepFM
pretrain; those artifacts are not required to retrain locked K2.

Excluded relative paths:
- `vendor/0189d/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/encoder_assets/sleepfm/checkpoints/model_base/config.json`
- `vendor/0189d/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/LICENSE`
- `vendor/0189d/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/README.md`
- `vendor/0189d/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/sleepfm/models/__init__.py`
- `vendor/0189d/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/sleepfm/models/models.py`
- `vendor/0200_r2/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/encoder_assets/sleepfm/checkpoints/model_base/config.json`
- `vendor/0200_r2/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/LICENSE`
- `vendor/0200_r2/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/README.md`
- `vendor/0200_r2/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/sleepfm/models/__init__.py`
- `vendor/0200_r2/vendor/0167/vendor/0160/vendor/0150/vendor/lotus_e3d1ad0/artifacts/external/sleepfm-clinical/sleepfm/models/models.py`

Sealed `LAUNCH.sh` / `LAUNCH_AUTHORIZED` (false) were copied as provenance
only. This draft must not be used to launch official rtx ROOT A/B training.

The official small-set `world_0189d.npz` remains on rtx and was not copied
into this draft.

## Restoration after first Docker smoke (2026-11-30)

The first successful image build / failed train revealed that `core0167.check_vendor`
requires the sealed SleepFM-clinical **source/docs/config** files under
`lotus_e3d1ad0/artifacts/` (two `.py` files, plus LICENSE, README, and
`model_base/config.json`). Those files were restored as byte copies from the
same sealed tree. Still **no** `.pt` / `.npz` / checkpoint weights, and still
no official `world_0189d.npz`. Official K2 does not use a SleepFM pretrain;
the files are present only so the vendored 0167 pin check can pass at import.
