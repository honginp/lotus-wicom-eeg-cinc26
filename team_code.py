#!/usr/bin/env python
"""Team entry points for the George B. Moody PhysioNet Challenge 2026.

Required entry points keep the official signatures from
physionetchallenges/python-example-2026 (train_model / load_model / run_model).
Do not change those argument lists.

train_model retrains the locked encoder and head recipe (0189d encoder +
0200 L2/L3 heads, Q4 fusion) on the organizers' data_folder using a
3-site-complete split. It does not load already-trained Challenge-data
weights as the scored model.

Seed count is set in pins/challenge_seed_budget.json.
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
    """Official required hook. Retrains the locked recipe on data_folder."""
    if verbose:
        print("team_code.train_model: retrain path.")
        print("data_folder=", data_folder)
        print("model_folder=", model_folder)
        print("csv_path=", csv_path)
    # csv_path is accepted to keep the official signature; 0150/0146 channel
    # derivation uses the vendored locked reader, not this CSV.
    train_challenge_model(data_folder, model_folder, verbose, csv_path=csv_path)


def load_model(model_folder, verbose):
    """Official required hook. Loads artifacts written by train_model only."""
    if verbose:
        print("team_code.load_model")
        print("model_folder=", model_folder)
    return load_challenge_model(model_folder, verbose)


def run_model(model, record, data_folder, verbose):
    """Official required hook. Returns (binary_output, probability_output)."""
    if verbose:
        print("team_code.run_model")
        print("data_folder=", data_folder)
    return run_challenge_model(model, record, data_folder, verbose)
