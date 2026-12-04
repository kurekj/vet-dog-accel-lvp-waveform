# Deep learning estimation of the left ventricular pressure waveform from an epicardial accelerometer in anaesthetised dogs — analysis code

Code accompanying the manuscript submitted to *Scientific Reports* (submission
72d0b394-4474-48f9-a41b-faf14990b2d2), including the analyses added in revision 1.

## Data

The code analyses the public PhysioNet dataset *Epicardially attached cardiac
accelerometer data from canines and porcines* v1.0.0
(https://doi.org/10.13026/5xmr-zd88, Open Data Commons Attribution License v1.0).
Only the canine series (`MK`, `MV`) are used. The data are **not** redistributed here;
download them from PhysioNet into `data/` of a work directory and run the scripts from that directory (all paths are relative to it).

## Environment

Python 3.14, PyTorch 2.13 (CUDA), NumPy, SciPy, scikit-learn, matplotlib
(see `requirements.txt`). Training was run on NVIDIA L40S GPUs; a single
leave-one-dog-out fold trains in about one to three minutes.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 1 | `prep.py` | load canine JSON files, zero-phase 0.5 Hz high-pass, reference beat fiducials -> `prep/canine.npz`, `prep/index.csv` |
| 2 | `make_queue.py`, `make_queue_v2.py`, `run_*.sh`, `master_v*.sh` | task queues of the original study (LODO folds, ablations, design sweep, seeds) |
| 3 | `train_lvp.py`, `models.py` | train/evaluate one LODO fold of a waveform model (`--rt c|b` selects the causal input variants of the revision) |
| 3 | `train_ridge.py`, `train_cls.py`, `ssl_pretrain.py` | linear baseline, end-to-end state classifier, self-supervised pretraining |
| 4 | `select_winner.py` | validation-only selection of the configuration |
| 5 | `personalize.py` | one-recording personalisation (fine-tuning on the dog's baseline recordings) |
| 6 | `eval_noise.py`, `eval_saliency.py`, `bench_latency.py`, `cls_delta.py`, `cal_extra.py` | robustness, occlusion sensitivity, latency, linear probes, calibrated comparisons |
| 7 | `analyze_master.py` | statistics, tables and figures of the original submission |
| R1 | `prep_rt.py` | **revision**: forward-only (causal) input conditioning; expanding and baseline-anchored standardisation |
| R1 | `eval_stream.py` | **revision**: streaming inference with bounded look-ahead |
| R1 | `analyze_r1.py` | **revision**: calibration tiers incl. once-per-dog baseline calibration, reference-only null predictors, changes from baseline, real-time pipeline (causal smoothing, beats detected from the estimate), ischaemia probe within the MK series, descriptive physiology statistics |
| R1 | `make_numbers_r1.py` | turns `analysis_r1/r1_summary.json` into the LaTeX macros and the real-time table of the revised manuscript |
| R1 | `master_r1.sh`, `status_r1.sh` | orchestration of the revision runs |
| R1 | `run_dupfix.sh` | sensitivity re-training of the two folds affected by the duplicated recording (MV19/MV20), `train_lvp.py --exclude` |
| R1b | `amp_sens.py` | **revision, exploratory**: response of the trained networks to a change of input amplitude |
| R1b | `delta_feat.py` | **revision, exploratory**: reference-free accelerometer features as log-ratios to the dog's baseline recording; ridge / gradient-boosting estimators of the change of systolic LVP and dP/dtmax, leave-one-dog-out, against the no-change predictor |
| R1b | `delta_hybrid.py` | **revision, exploratory**: two-stage estimator (shape from the U-Net ensemble, change of offset and gain from the features) |
| R1b | `train_rel.py`, `eval_rel.py`, `master_r1b.sh` | **revision, exploratory**: networks trained in units of the baseline recording (`--amp`: amplitude pathway; `--norm bn`: batch normalisation, via `MODEL_NORM` in `models.py`) and their evaluation with one calibration per dog |
| R1b | `analyze_r1b.sh`, `make_numbers_r1b.py` | runs all exploratory analyses (with and without the dogs MV19/MV20) and turns `analysis_r1b/*.json` into LaTeX macros and tables |
| R1c | `controls_r1c.py`, `run_clean17.sh`, `locked_r1c.py`, `make_numbers_r1c.py`, `make_numbers_r1d.py` | **revision**: controls of the exploratory analyses, re-training without the duplicated recording (17 folds x 5 seeds), locked trending re-analysis, LaTeX macros and tables |
| R1 | `assemble_ms_r1.py`, `build_r1.sh`, `flatten_scirep_local.py` | assembly of the manuscript sources (not needed to reproduce the statistics) |

## Results included

`results/analysis/`, `results/analysis_r1/` `results/analysis_r1b/` (exploratory analyses) and `results/analysis_r1c/` (controls, locked re-analysis) contain the summary statistics
(`summary.json`, `r1_summary.json`), the beat-level tables and the recording-level
change-from-baseline tables from which every number, table and figure of the
manuscript is generated.

## Licence

Code: MIT (see `LICENSE`). The PhysioNet data remain under their own licence.
