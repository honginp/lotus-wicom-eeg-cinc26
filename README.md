# Lotus WICOM EEG — George B. Moody PhysioNet Challenge 2026

Team: **Lotus Sleep Analysts**

This repository is the Challenge entry of Lotus Sleep Analysts. It uses the official Python example as its template:

- Official template: https://github.com/physionetchallenges/python-example-2026
- Challenge website: https://moody-challenge.physionet.org/2026/
- Data and evaluation: https://physionetchallenges.org/2026/#data

## Approach

`train_model` retrains a locked sleep-EEG encoder and night-level head recipe on the organizers' `data_folder` using a 3-site-complete split, then writes inference assets only to `model_folder`. Inference embeds each held-out record with SWAD-averaged encoders, applies L2 and L3 heads, and fuses them with a six-encoder inductive ensemble and Q4 combination.

The default seed list in `pins/challenge_seed_budget.json` is a conservative placeholder and should be confirmed before official submission so that training and inference fit the organizer compute limits.

## What you can and cannot edit

Please edit team code in:

- `team_code.py` — official `train_model` / `load_model` / `run_model` hooks
- `lotus_cinc_adapter.py` — training and inference adapter
- `requirements.txt` and `Dockerfile` (except the three official Challenge lines marked `DO NOT EDIT`)

Please do **not** edit these official wrappers; the organizers run unedited copies:

- `train_model.py`
- `run_model.py`
- `helper_code.py`

Vendored training source under `vendor/` is a sealed copy of the locked recipe and should not be edited.

## How to train, run, and evaluate

Install dependencies (or use Docker, below):

    pip install -r requirements.txt

Train:

    python train_model.py -d training_data -m model

Run a trained model:

    python run_model.py -d holdout_data -m model -o holdout_outputs

Evaluate (official flags require label, prediction, and prevalence CSV paths):

    python evaluate_model.py -d holdout_labels.csv -o holdout_outputs/demographics.csv -p prevalence_labels.csv -s scores.csv

Training and held-out data follow the official Challenge layout described on the [Challenge website](https://physionetchallenges.org/2026/#data).

## Docker

The image is based on the official three-line Challenge layout and the plain tag `python:3.10.1-buster`.

    docker build -t lotus-wicom-eeg-cinc26 .

    docker run --rm --network none \
      -v /path/to/training_data:/challenge/training_data:ro \
      -v /path/to/model:/challenge/model \
      lotus-wicom-eeg-cinc26 python train_model.py -d training_data -m model -v

    docker run --rm --network none \
      -v /path/to/holdout_data:/challenge/holdout_data:ro \
      -v /path/to/model:/challenge/model:ro \
      -v /path/to/holdout_outputs:/challenge/holdout_outputs \
      lotus-wicom-eeg-cinc26 python run_model.py -d holdout_data -m model -o holdout_outputs -v

A local packaging smoke test (synthetic fixture only, not a scored model) can be run on a machine that already has Docker:

    python scripts/make_synthetic_fixture.py
    bash scripts/docker_smoke.sh

## Repository layout

- Official wrappers: `train_model.py`, `run_model.py`, `helper_code.py`, `evaluate_model.py`
- Team code: `team_code.py`, `lotus_cinc_adapter.py`
- Dependencies: `requirements.txt`, `Dockerfile`
- Pins and seed budget: `pins/`
- Vendored locked training source: `vendor/`
- Authors: `AUTHORS.txt`

## Useful links

- [Challenge website](https://physionetchallenges.org/2026/)
- [Official Python example](https://github.com/physionetchallenges/python-example-2026)
- [Challenge discussion forum](https://groups.google.com/forum/#!forum/physionet-challenges)
