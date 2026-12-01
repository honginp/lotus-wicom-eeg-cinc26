"""Pickle-safe facade over the frozen CPU LightGBM subprocess runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np


WORKER = Path(__file__).with_name("r8_v4_lightgbm_worker.py")


class ExternalLightGBMClassifier:
    """A sklearn-shaped classifier whose LightGBM ABI lives in a bound CPU Python."""

    def __init__(
        self,
        *,
        seed: int,
        num_leaves: int,
        bridge_root: str | Path | None = None,
        python_executable: str | Path | None = None,
    ) -> None:
        self.seed = int(seed)
        self.num_leaves = int(num_leaves)
        self.bridge_root = str(
            Path(
                bridge_root
                or os.environ.get("LOTUS_R8_LIGHTGBM_BRIDGE_ROOT", "r8_v4_lightgbm_bridge")
            ).resolve()
        )
        self.python_executable = str(
            Path(
                python_executable
                or os.environ.get("LOTUS_R8_LIGHTGBM_PYTHON", sys.executable)
            ).absolute()
        )
        self.model_text = ""
        self.classes_ = np.asarray([0, 1], dtype=int)

    def _new_call_root(self, mode: str) -> Path:
        root = Path(self.bridge_root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{mode}-{uuid.uuid4().hex}"
        path.mkdir()
        return path

    def _params(self) -> dict[str, Any]:
        return {
            "objective": "binary",
            "n_estimators": 200,
            "learning_rate": 0.03,
            "num_leaves": self.num_leaves,
            "min_child_samples": 20,
            "reg_lambda": 10.0,
            "max_bin": 63,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "scale_pos_weight": 2.0,
            "random_state": self.seed,
            "n_jobs": 4,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "ExternalLightGBMClassifier":
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=int)
        if x.ndim != 2 or y.shape != (len(x),) or set(y.tolist()) != {0, 1}:
            raise ValueError("LightGBM bridge fit inputs must be aligned binary data")
        call = self._new_call_root("fit")
        feature_path = call / "features.npy"
        label_path = call / "labels.npy"
        params_path = call / "params.json"
        model_path = call / "model.txt"
        prediction_path = call / "predictions.npy"
        np.save(feature_path, x, allow_pickle=False)
        np.save(label_path, y, allow_pickle=False)
        params_path.write_text(
            json.dumps(self._params(), sort_keys=True) + "\n", encoding="utf-8"
        )
        subprocess.run(
            [
                self.python_executable,
                str(WORKER),
                "--mode",
                "fit",
                "--features",
                str(feature_path),
                "--labels",
                str(label_path),
                "--model",
                str(model_path),
                "--predictions",
                str(prediction_path),
                "--params",
                str(params_path),
            ],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        self.model_text = model_path.read_text(encoding="utf-8")
        if not self.model_text.startswith("tree"):
            raise ValueError("LightGBM bridge model text is invalid")
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if not self.model_text:
            raise ValueError("LightGBM bridge has not been fitted")
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("LightGBM bridge inference requires a matrix")
        call = self._new_call_root("predict")
        feature_path = call / "features.npy"
        model_path = call / "model.txt"
        prediction_path = call / "predictions.npy"
        np.save(feature_path, x, allow_pickle=False)
        model_path.write_text(self.model_text, encoding="utf-8")
        subprocess.run(
            [
                self.python_executable,
                str(WORKER),
                "--mode",
                "predict",
                "--features",
                str(feature_path),
                "--model",
                str(model_path),
                "--predictions",
                str(prediction_path),
            ],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        positive = np.load(prediction_path, allow_pickle=False).astype(float)
        return np.column_stack((1.0 - positive, positive))
