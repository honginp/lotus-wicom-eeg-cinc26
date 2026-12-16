"""Physiologically conditioned sleep-EEG framework for cross-site cognitive impairment prediction.

Modules
-------
- ``wicom.edf_reader``: Pure-NumPy 16-bit EDF/EDF+C signal reader.
- ``wicom.eeg_preprocessing``: Four-channel bipolar EEG derivation, 64 Hz resampling,
  per-night median/MAD standardization, CAISR sleep-stage alignment, and stratified epoch sampling.
- ``wicom.contrastive_encoder``: Five-block group-normalized 1D-CNN encoder, sleep-EEG augmentations,
  all-stage (Branch A) and within-stage (Branch B) contrastive pretraining, and second-half weight averaging.
- ``wicom.stage_mil_ranking``: Stage-aware gated multiple-instance learning (MIL) head, age-matched
  case-control pairwise ranking (softplus and bounded margin-square), inductive training-percentile ranking,
  and 50/50 dual-branch rank fusion (WICOM).
"""

__all__ = [
    "edf_reader",
    "eeg_preprocessing",
    "contrastive_encoder",
    "stage_mil_ranking",
]
