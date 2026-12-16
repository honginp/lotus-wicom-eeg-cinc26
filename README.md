# Sleep-Stage-Conditioned Contrastive Learning and Age-Matched Ranking for Cross-Site Cognitive Impairment Prediction from Sleep-EEG

**Team:** Lotus Sleep Analysts  
**Authors:** Hongi Nagaputra and Weijie Sheng (School of Software Engineering, Yangzhou University)

This repository provides the reproducible training and inference implementation accompanying our post-Challenge methodological study on the **George B. Moody PhysioNet Challenge 2026** multi-center longitudinal polysomnography cohorts:

- **Challenge website:** https://moody-challenge.physionet.org/2026/
- **Official Python template:** https://github.com/physionetchallenges/python-example-2026
- **Data and evaluation rules:** https://physionetchallenges.org/2026/#data

---

## Methodological Overview

Overnight sleep electroencephalography (EEG) contains subtle prodromal markers years before clinical cognitive impairment ($\mathrm{CI}+$) diagnosis, yet naive models easily latch onto coarse sleep-stage proportions, baseline chronological age differences, and inter-hospital instrumentation shifts. Our framework conditions learning on non-disease physiology at two levels using the four routine clinical scalp derivations (`C3-M2`, `C4-M1`, `O1-M2`, `O2-M1`) resampled to 64 Hz:

1. **Per-Night Robust Standardization & Automated Stage-Stratified Sampling (`wicom/eeg_preprocessing.py`):**
   - Derives bipolar signals directly or via active-minus-contralateral-mastoid subtraction, centers each channel per night by its median, scales by $1.4826 \times \mathrm{MAD}$ (clipped to $\pm 20$), and samples up to 128 non-overlapping 30 s epochs stratified across automated CAISR sleep stages (`W`, `N1`, `N2`, `N3`, `REM`).
2. **Sleep-Stage-Conditioned Contrastive Pretraining & Weight Averaging (`wicom/contrastive_encoder.py`):**
   - Pretrains a 163,280-parameter five-block group-normalized 1D-CNN encoder (zero batch normalization) over 50 cosine-scheduled AdamW epochs across a fixed $2 \times 3$ augmentation-and-supervision grid (`weak`/`strong` $\times$ $\alpha \in \{0.1, 0.3, 1.0\}$).
   - **Branch B (Stage-Conditioned Core):** Restricts contrastive negative pairs strictly to epochs sharing the same sleep stage to suppress macro-stage shortcuts.
   - **Branch A (All-Stage Reference):** Draws contrastive negatives across all sleep stages for ablation comparison and optional dual-branch rank fusion.
   - Stabilizes each sub-model by uniformly averaging the 13 even-numbered encoder snapshots from the second half of pretraining (`Epochs 26, 28, ..., 50`).
3. **Stage-Aware Gated MIL & Age-Matched Case–Control Ranking (`wicom/stage_mil_ranking.py`):**
   - Pools frozen epoch representations within each active sleep stage ($n_k \ge M_{\min} = 5$) via a 3,604-parameter stage-aware gated multiple-instance learning (MIL) head regularized by shared-core shrinkage ($\lambda = 50$) and a symmetric Dirichlet stage prior ($\alpha_{\pi} = 5.0$).
   - Optimizes pairwise concordance strictly across fit-set case–control pairs matched within two years of baseline age ($|\mathrm{age}_i - \mathrm{age}_j| \le 2$), using bounded unit-margin square ranking ($m = 1$) on Branch B and logistic pairwise softplus on Branch A.
   - Maps test logits strictly inductively to empirical percentile ranks against training-set scores alone (zero target-site statistics), outputting either the standalone 1.00M-parameter stage-conditioned model (`branch_b_core`) or optional 2.00M-parameter 50/50 dual-branch rank fusion (`wicom_fusion`, abbreviated **WICOM**).

No pretrained weights are shipped in this repository; `train_model.py` trains all encoders, embedding normalizers, and MIL heads from scratch on `training_data`.

---

## Repository Structure

- `wicom/` — Core scientific implementation:
  - `wicom/edf_reader.py` — Pure-NumPy 16-bit EDF / EDF+C signal and header reader.
  - `wicom/eeg_preprocessing.py` — Four-channel bipolar derivation, 64 Hz polyphase resampling, per-night median/MAD scaling, and CAISR stage-stratified 128-epoch sampling.
  - `wicom/contrastive_encoder.py` — Group-normalized 1D-CNN encoder, EEG augmentations, within-stage vs. all-stage contrastive pretraining, and 13-snapshot weight averaging.
  - `wicom/stage_mil_ranking.py` — Stage-aware gated MIL pooling, age-matched case–control pairwise ranking, inductive ECDF percentile ranking, and dual-branch rank fusion.
- `config/training_config.json` — Seed list, fixed hyperparameters, and inference mode (`wicom_fusion` or `branch_b_core`).
- `team_code.py` & `lotus_cinc_adapter.py` — Official Challenge `train_model`, `load_model`, and `run_model` hooks and pipeline orchestrator.
- `train_model.py`, `run_model.py`, `evaluate_model.py`, `helper_code.py` — Unmodified official PhysioNet Challenge 2026 CLI wrappers.
- `scripts/make_synthetic_fixture.py` & `scripts/docker_smoke.sh` — Synthetic 6-record packaging smoke test.

---

## Training, Inference, and Evaluation

### Local Python Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Train from scratch on Challenge-formatted training data:

```bash
python train_model.py -d training_data -m model -v
```

Run inductive inference on held-out recordings:

```bash
python run_model.py -d holdout_data -m model -o holdout_outputs -v
```

Evaluate predictions with the official Challenge scorer:

```bash
python evaluate_model.py \
  -d holdout_labels.csv \
  -o holdout_outputs/demographics.csv \
  -p prevalence_labels.csv \
  -s scores.csv
```

To configure multi-seed training (e.g., 5 seeds) or standalone single-branch inference, edit `config/training_config.json` or pass `WICOM_SEEDS=56,57,58,59,60`.

### Docker Execution (Network-Isolated Challenge Environment)

```bash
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
```

To run a fast end-to-end container packaging smoke test on synthetic waveforms:

```bash
python scripts/make_synthetic_fixture.py
bash scripts/docker_smoke.sh
```

---

## Reproducibility Note

The exact container snapshot evaluated by the PhysioNet Challenge 2026 organizers during blind extended-phase hidden-hospital scoring (`Submissions E7 & E8`) is preserved in git history at tag `cinc26-extended-eval-546c383` (commit `546c38377329c01efa99945d87ac5f308a7db430`). The modular `wicom/` package on `main` provides identical numerical behavior (`0.00e+00` maximum tensor and score difference) in a clean, self-contained layout.
