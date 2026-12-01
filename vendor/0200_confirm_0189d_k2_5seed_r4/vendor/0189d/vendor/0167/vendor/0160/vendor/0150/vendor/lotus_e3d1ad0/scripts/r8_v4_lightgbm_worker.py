#!/usr/bin/env python3
"""CPU-only subprocess worker for the frozen LightGBM expert."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("fit", "predict"))
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--params", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    features = np.load(args.features, allow_pickle=False)
    if features.ndim != 2:
        raise ValueError("LightGBM bridge features must be a matrix")
    if args.mode == "fit":
        if args.labels is None or args.params is None:
            raise ValueError("fit mode requires labels and params")
        labels = np.load(args.labels, allow_pickle=False).astype(int)
        params = json.loads(args.params.read_text(encoding="utf-8"))
        model = lgb.LGBMClassifier(**params)
        model.fit(features, labels)
        model.booster_.save_model(str(args.model))
        probabilities = model.predict_proba(features)[:, 1]
    else:
        booster = lgb.Booster(model_file=str(args.model))
        probabilities = booster.predict(features)
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (len(features),) or not np.isfinite(values).all():
        raise ValueError("LightGBM bridge produced invalid probabilities")
    np.save(args.predictions, values, allow_pickle=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
