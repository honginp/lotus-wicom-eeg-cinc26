# ADDENDUM 2026-11-05 -- fail1 site decode (0200_confirm_0189d_r1_r2)

## Symptom
Server run of sealed `0200_confirm_0189d_r1_r1` (MD5SUMS e148ccb5...) failed at step `gate`, rc 1:

```
File ".../steps0200.py", line 75, in cmd_gate
  pf = _point(spa, fb, W)
File ".../steps0200.py", line 46, in _point
  out = {f: float(spa.age_auc(W["y"][W["site"] == f], ...)) for f in c.SITES}
IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed
```

Pre-steps OK: md5 88/88, make_pins rc0 (pins_run ca2f70a4), probe rc3.

## Root cause (confirmed)
`inputs0200.world()` did:

```
z["site"].astype(str) if z["site"].dtype.kind in "USua" else _site_from_bytes(...)
```

Real 0189d `world_0189d.npz` stores `site` as **uint8 shape (N,5)** ASCII bytes (`dtype.kind == 'u'`),
written by 0189d prep as `site.astype("S5").view(np.uint8).reshape(-1, 5)`. The `'u'` in `"USua"` sent it to
`astype(str)`, producing a **2-D (N,5) string array**. Then `W["site"] == f` is a 2-D mask, and indexing
`W["y"][mask]` raises IndexError.

Selftest missed it because synth wrote `site` as a **1-D string** array (and also wrote `night_ids`, used
`ST int64 (N,32)`), not the real format (`ids_md5`, `ST int8 (N,128)`, no `night_ids`).

## Fix
1. `inputs0200.decode_site` / `world()`: if `ndim==2` and integer kind -> per-row ASCII decode (strip NUL);
   if kind in `US` 1-D -> `astype(str)`; object -> `str`; then assert `site.ndim==1`, `len==N`,
   `set(site) subset c.SITES` (else rc5). Also assert y/age/usable 1-D length N; ST/M shape consistency.
2. `synth0200`: write world **exactly** in real 0189d format (site uint8[N,5], ids_md5 uint8[32], ST int8[N,128],
   M bool[N,128], no night_ids). Emb width follows K=128.
3. Selftest: format assert; unit tests for uint8[N,5] / 1-D str / object; dedicated `cmd_gate` e2e on that world
   asserting `W["site"].ndim==1`.
4. Gate: refuse if `W["site"].ndim != 1` or `fb.shape != (N,)`.
5. ROOT after fail1: do not delete existing ROOT. Archive with `cp -a` to `..._fail1`; relaunch with **new** ROOT
   via `ROOT_0200` / `LAUNCH.sh --root` (rc4 write-once unchanged). pins_run embeds D only -- reuse if pins.json
   unchanged; re-run make_pins if new TMPR. Exact commands in `NOTE_FOR_HEAD.md` section "Relaunch after fail1".

## Files changed (r1 -> r2 package)
- `inputs0200.py` -- robust site decode + asserts
- `synth0200.py` -- real 0189d world dtypes/keys
- `steps0200.py` -- gate site/fb shape guards
- `selftest0200.py` -- format + gate_only e2e checks
- `selftest_units0200.py` -- U12 decode_site; U8 cap 15 KB
- `LAUNCH.sh` -- `--root` / `--tmpr` overrides
- `NOTE_FOR_HEAD.md` -- relaunch section
- `ADDENDUM_2026-11-05_fail1_site_decode.md` -- this file
- `IMPL_NOTES.md` -- fail1 pointer
- `selftest_0200_box_output.txt` -- refreshed after full selftest
- `MD5SUMS` -- resealed last

**Not edited:** LOCKED `DESIGN.md`, `pins_design.json`.

## Audit of other 0189d npz readers
- `fb()`: now asserts 1-D float64.
- `load_emb`: asserts rank-3.
- `score0200.ensemble_from_0189d` / our fits: numeric 1-D te_score/fit_score only (no site field).
- `fit0200` / `score0200` / `stats0200`: consume `W["site"]` only after `world()` decode -- fixed at source.
- Output `save_npz_once` already forbids night_ids / string arrays.
