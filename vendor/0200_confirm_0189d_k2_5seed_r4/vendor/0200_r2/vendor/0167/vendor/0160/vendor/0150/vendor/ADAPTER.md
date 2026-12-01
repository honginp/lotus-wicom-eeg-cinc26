# Adapter note — vendor/lotus_e3d1ad0

- Source: `/workspace/research/archive_lenovo/repos/lotus-analyst26__codex-b2a1/head` at commit
  `e3d1ad0667e255b69d758973add94b67f0129483` (entry 2353).
- Copy is **verbatim** (31/31 sha256 + git blob vs `_head.tsv`). **Do not edit** files under
  `vendor/lotus_e3d1ad0/`. The archive itself is never modified.
- `core0148.py` imports Lotus helpers by putting `vendor/lotus_e3d1ad0` on `sys.path` and calling
  `scripts.r8_v4_*` / `evaluate_model.compute_auroc_age` unchanged.
- A0/A1 training loop for **2 training sites** lives in `core0148.fit_predict_a1_fold` (thin wrapper over
  `_fit_predict`, `build_feature_variants`, `select_convex_weights`, `TREE_POLICY`, `SEEDS`). It does **not**
  call `_validate_matrix_inputs` (that helper requires exactly 3 sites).
- Optional `LOTUS_R8_LIGHTGBM_PYTHON` bridge in vendored estimators is unused when lightgbm is installed in-process
  (the granted exception path).
