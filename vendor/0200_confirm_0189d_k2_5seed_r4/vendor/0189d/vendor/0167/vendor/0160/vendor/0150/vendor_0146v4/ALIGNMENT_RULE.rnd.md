# 0146 v4 — LOCKED stage-to-PSG ALIGNMENT RULE (rnd, written 2026-10-27 UTC+8 BEFORE any v4 code change)
Status: Hongi OK (version 4) 2026-10-27 16:27 UTC+8. (Rule text locked 16:26:11 UTC+8, md5 f7b9727389bf3e1efb76ecc206cfc5e7,
before any v4 code change at 16:27:12; only this status line changed afterwards.) Applies to code "0146 extract 1.0.3" (package 0146_v4). Supersedes the v1–v3 rule
("offset = annotation-EDF start − PSG start; shift on the 30-s grid; |offset| > 3600 s -> source dropped"), which made every
night 'too_large' on the server (annotation EDF headers carry the placeholder start date 01.01.85; aggregates only, Head
diag 16:22 UTC+8). The rule below is taken from documentation + official code + earlier team code, NOT from our results
(the server results only told us the v1–v3 rule was invalid; no parameter below was tuned on them).

## 1. Sources (quoted, retrieved 2026-10-27)
[C] Challenge page https://physionetchallenges.org/2026/ (same text at https://moody-challenge.physionet.org/2026/)
  - "Each study includes synchronized physiological signals and human and automated annotations of sleep stages, arousals,
    and respiratory and limb movement events."
  - "shifting sleep study and diagnosis dates by randomly chosen integers between ±365 days for each patient."
  - "Sleep stages were scored by a human rater every 30 seconds"; CAISR "classif[ies] 30-second epochs … the dataset provides
    the predicted sleep stage (stage_caisr) for each epoch … 1 = N3, 2 = N2, 3 = N1, 4 = REM, and 5 = Wake, 9 = Unavailable."
  - Silent on the annotation EDF header start date/time and on any offset.
[H] Human Sleep Project v3.0 (the source dataset of the Challenge) https://bdsp.io/content/hsp/3.0/ , "Preprocessing and Validation":
  - "Annotation files were temporally aligned to the EDF signals via the measurement start time ("meas_date" in the EDF files).
    Intermittent misalignments (typically ~10 s) were detected and corrected to ensure 1:1 correspondence between annotations
    and physiological data."
  - "human and CAISR annotations were aligned at a uniform temporal resolution (30-second epochs for sleep staging and 1-second
    intervals for event-level annotations)."  CAISR: "four synchronized annotation layers: (1) 30-s sleep stages, (2) 1-s
    apnea/RERA events, (3) 0.5-s arousals, and (4) 1-s limb movements."
  - i.e. alignment was done UPSTREAM by the data provider; the released annotation layers are already in 1:1 correspondence
    with the signals. HSP v2.0 (https://bdsp.io/content/hsp/2.0/): "Stages were annotated in 30 second contiguous intervals";
    "Dates have been shifted".
[A] CAISR app README https://github.com/bdsp-core/CAISR-App (raw README.md lines 249-296): CAISR output rows are indexed from
    the start of the input recording ("start_idx | Start sample index in the 200 Hz source .h5 file"; stage "9 | No stage
    (undefined / padded)") — CAISR epochs are counted from PSG sample 0 by construction.
[G] Official example code https://github.com/physionetchallenges/python-example-2026 (helper_code.py, team_code.py, main):
    annotation EDFs are loaded with edfio.read_edf like the PSG; NO start-time/offset handling anywhere; annotations are used
    from index 0 as whole-night arrays, and the annotation length is taken as the recording length:
    team_code.py l.403 `total_hours = len(algo_data.get('resp_caisr', [])) / 3600.0`; stage summaries l.428-442 / 493-505
    use `stages[stages < 9.0]`. README.md: no alignment text.
[T] Earlier team code (same dataset; audited copy in /workspace/audit_tmp/audit_0139/shim, md5 8537e66d…):
    - research/external/code_mirror/uji5_stage.py l.245-255 read_stage (stage_caisr via edfio, start date never read);
      l.526 `n_ep = min(eeg100.shape[0], eeg128.shape[0], int(stages.shape[0]))`, l.532 `stage = stages[:n_ep]`
      -> stage epoch k = PSG epoch k from PSG start, truncate to the shorter.
    - neuroai/features.py (lotus-analyst26 mirror, md5 0646a5d2…) l.709-711 `stage = np.full(n_ep, -1)`;
      `n = min(n_ep, int(stages.size))`; `stage[:n] = stages[:n]` -> same rule; decode_stages l.729 (= our decoder).
    - rnd/exp/0135_v3/code/caisr_ahi.py l.216-217 `n = min(len(resp), len(st1))`; `len_mismatch_s = abs(len(resp) - len(st1))`
      -> truncate to min AND count the mismatch.
    Only 0146 v1–v3 (never past the probe) used header start times. Docs + official code + team code agree.
Docs are SILENT on: the meaning of the annotation-EDF header start date/time (observed placeholder 01.01.85), and on what
to do when lengths differ. Points 2.3–2.5 are therefore rnd's proposal following the team convention [T], labelled as such.

## 2. The rule (locked)
2.1 Index-0 alignment (from [C] "synchronized", [H] "1:1 correspondence", [A], [G], [T]): stage sample k of `stage_expert`
    (human) and of `stage_caisr` (CAISR) covers PSG seconds [30k, 30k+30) counted from the PSG EDF record start; it maps to
    0146 grid epoch k. Same rule for both sources.
2.2 The annotation EDF header start date AND time are IGNORED for alignment (not used, not compared, no offset/shift).
    The probe may count, as a labelled diagnostic only, how often the header clock differs from the PSG clock; it never gates.
2.3 Epoch counts (header-based, identical in probe and extraction):
    n_psg = floor(nrec × record_duration / 30 + 1e-6) of the PSG EDF;
    n_src = number of stage epochs after the decoder's decimation (fs > 1/20 Hz -> every round(fs×30)-th sample; else every
    sample) = ceil(n_samples / step);  Δ = n_src − n_psg (epochs; + = annotation longer).
2.4 Length handling (team convention [T], proposal): use the first min(n_grid, n_src) epochs, i.e. truncate to the shorter;
    grid epochs without a stage = −1 (not scored); stage epochs past the PSG are dropped. Allowed tolerance
    LEN_TOL_EP = 2 epochs (|Δ| ≤ 2: a partial last epoch on either side + one padded/rounded epoch; [G] treats annotation length
    as recording length, so a well-formed pair differs by at most rounding). |Δ| > 2 -> that SOURCE is not used for that night
    (stage = −2 "unavailable", like a missing file; counted in aggregates as 'len_mismatch'); the other source and the
    night's EEG features are unaffected.
2.5 STOP criterion (replaces 'offsets not mostly zero'; gate computed by the probe, step 1, rc 5 = STOP, before extraction):
    for every site × source, among nights with a readable stage track, STOP if
      (a) the fraction with |Δ| > LEN_TOL_EP is > 5 %, or
      (b) the median |Δ| is > LEN_TOL_EP epochs, or
      (c) readable stage tracks < 90 % of the site's nights.
    On STOP: no extraction; Head sends the probe JSON (aggregates: Δ class counts per site × source, no ids) to rnd; any rule
    change = a new package version (never an edit of v4).
2.6 Δ classes reported (counts only): eq (0), pm1, pm2, short_3_20, short_21_120, short_gt120, long_3_20, long_21_120,
    long_gt120 (+ missing_file / no_stage_signal / unreadable). Thresholds fixed here, not data-derived.
2.7 Output compatibility: npz schema unchanged ("0146_features_v1"); `offset_s` = 0.0 for a used source (rule offset),
    NaN for an unused one. Extraction maths otherwise unchanged.
