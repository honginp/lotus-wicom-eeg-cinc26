# Third-party notices

This source-only handoff vendors the minimum runtime files from the SleepFM
clinical foundation-model project: `sleepfm/models/models.py`, its channel-group
configuration, and the frozen base checkpoint/configuration. The upstream
license and README are retained verbatim at
`artifacts/external/sleepfm-clinical/LICENSE` and
`artifacts/external/sleepfm-clinical/README.md`.

The SleepFM base checkpoint is a static pretrained encoder asset. It is not a
Challenge-trained artifact and is never updated by `train_model`. Every
Challenge embedding, head, tree, and fusion weight is derived from the supplied
Challenge training folder at runtime.

Runtime Python dependencies and their exact prepared versions are listed in
`requirements.txt`. The model runtime performs no download or network request;
the remote reproduction command records a system-call trace for independent
offline verification.
