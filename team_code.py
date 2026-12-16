#!/usr/bin/env python
"""Official PhysioNet Challenge 2026 entry points for the physiologically conditioned sleep-EEG framework.

Required entry points preserve the official signatures from
physionetchallenges/python-example-2026 (train_model / load_model / run_model).

``train_model`` retrains the two-level framework from scratch on ``data_folder``:
  1. Four-channel bipolar sleep-EEG resampling (64 Hz), per-night median/MAD
     standardization, and automated CAISR sleep-stage-stratified epoch sampling.
  2. Group-normalized 1D-CNN contrastive pretraining across a 2x3 augmentation
     and stage-supervision grid with 13-snapshot second-half weight averaging
     (Branch B: within-stage negatives; Branch A: all-stage negatives).
  3. Stage-aware gated multiple-instance learning (MIL) with age-matched
     case-control pairwise ranking (|age_i - age_j| <= 2 years) and inductive
     training-percentile rank fusion (WICOM).
"""
from __future__ import annotations

import os

from helper_code import *
from lotus_cinc_adapter import (
    load_challenge_model,
    run_challenge_model,
    train_challenge_model,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_PATH = os.path.join(SCRIPT_DIR, "channel_table.csv")


def train_model(data_folder, model_folder, verbose, csv_path=DEFAULT_CSV_PATH):
    """Official required training hook. Fits all encoders and MIL heads from scratch on data_folder."""
    if verbose:
        print("team_code.train_model: starting from-scratch training.")
        print("data_folder=", data_folder)
        print("model_folder=", model_folder)
    train_challenge_model(data_folder, model_folder, verbose, csv_path=csv_path)


def load_model(model_folder, verbose):
    """Official required model-loading hook. Loads artifacts written by train_model."""
    if verbose:
        print("team_code.load_model")
        print("model_folder=", model_folder)
    return load_challenge_model(model_folder, verbose)


def run_model(model, record, data_folder, verbose):
    """Official required inference hook. Returns (binary_output, probability_output)."""
    if verbose:
        print("team_code.run_model")
        print("data_folder=", data_folder)
    return run_challenge_model(model, record, data_folder, verbose)
