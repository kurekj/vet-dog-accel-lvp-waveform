# Deep learning estimation of the left ventricular pressure waveform from an epicardial accelerometer in anaesthetised dogs: analysis code

Code and summary results of the second revision of the manuscript submitted to *Scientific Reports*
(submission 72d0b394-4474-48f9-a41b-faf14990b2d2). The first revision is release `v1.0-R1` of this repository.

## What changed in this release

- **Cohort.** Two dog identifiers of the public data set (MV19, MV20) share a 33 s segment of one recording.
  Both are excluded from the whole study. All analyses use 17 dogs and 117 recordings (`results/index.csv`),
  and every model was trained again.
- **Configuration.** The selection rule (lowest mean validation error in a one-seed sweep, with a margin of
  0.3 mmHg over the default) was applied to the 17-dog data. It selects the standard-width U-Net trained for
  120 epochs (`results/winner_validation_17dogs.json`, run prefix `ue120`). The configuration selected in the
  earlier versions (width x1.5, prefix `uwd`) is carried through the same analyses as a sensitivity analysis.
- **One start of scoring for the principal results.** The waveform, beat-agreement and change results on
  held-out dogs (`analyze_r1.py` and the exploratory scripts) score samples and beats from 4.096 s (sample 2048)
  of each recording, after the 2 s calibration window and the start-up of the streaming replay. A recording
  that serves as the reference of a dog contributes all its beats to the reference values. The validation
  errors of the sweep (overlapping windows) and the model-development analyses of `analyze_master.py`
  (whole recordings) do not use this rule.

## Data

The code analyses the public PhysioNet data set *Epicardially attached cardiac accelerometer data from canines
and porcines* v1.0.0 (https://doi.org/10.13026/5xmr-zd88, Open Data Commons Attribution License v1.0).
Only the canine series (`MK`, `MV`) are used. The data are not redistributed here.

## Environment

Python 3.14, PyTorch 2.13 (CUDA), NumPy, SciPy, scikit-learn, matplotlib (`requirements.txt`).
Training ran on NVIDIA L40S GPUs; one leave-one-dog-out fold trains in about one to three minutes.
Results of the same training differ between machines, so all runs of one analysis must come from one machine.

## Contents

| Path | Contents |
|---|---|
| `scripts/` | training, evaluation and analysis scripts with the selected configuration as main model |
| `scripts_width15/` | the scripts that differ when the width x1.5 configuration is the main model (sensitivity analysis) |
| `results/main_120epochs/` | summary statistics, beat-level and recording-level tables, figures: the numbers of the manuscript |
| `results/sensitivity_width15/` | the same for the sensitivity analysis |
| `results/index.csv`, `results/anchors.json` | the 117 recordings and the reference (anchor) recording of each dog |
| `results/run_manifest.csv` | every trained model: test fold, validation dog, training dogs, seed, settings, validation and test error |
| `results/winner_validation_17dogs.json` | validation errors of the sweep and the selected configuration |
| `results/duplicate_scan.txt` | output of `check_duplicates.py` on all 130 canine recordings |

`results/sensitivity_width15/winner.json` names the width x1.5 configuration because that directory was run
with it as main model; the record of the selection is `winner_validation_17dogs.json`.

## How the computation was run

The scripts are the copies that ran, with machine-specific paths replaced by the work directory (`.`).
They are run from a work directory that contains the scripts and the downloaded data in `data/`.
`train_cls.py` writes a temporary checkpoint to `/tmp`; all other paths are relative.

1. `prep.py` and `prep_rt.py` prepare all canine recordings (`prep/`). `check_duplicates.py` searches them for
   shared pressure segments.
2. `prep/index.csv` and `prep/anchors.json` are replaced by `results/index.csv` and `results/anchors.json`
   (17 dogs). All later scripts take the dogs from the index.
3. `make_queue_r2.py` and `master_r2.sh` run the sweep, the comparison models, the ablations, five seeds of the
   width x1.5 configuration and its analyses; `select_winner.py` writes the validation ranking.
   `make_queue_e120.py` and `master_e120.sh` run five seeds and all variants of the selected configuration.
   `run1.sh` is the task wrapper. `export_manifest.py` writes `run_manifest.csv`.
4. The analyses of the manuscript ran in a second work directory that links `runs/`, `personal/`, `ssl/`,
   `prep/` and `data/` of the first and holds the scripts of `scripts/`: `master_r2e.sh`, then `gbm_fix_r2e.sh`.
   The first invocation of the boosted probe in `master_r2e.sh` has no GPU and fails; `gbm_fix_r2e.sh` runs it
   with one and repeats `analyze_master.py`. The first work directory uses the scripts of `scripts_width15/`.
5. `rerun_analyses.sh <directory> <ue120|uwd>` repeats the CPU analyses.
6. `make_numbers_r2*.py` and `make_main_extra_r2.py` turn the result files into the numbers, tables and
   figures of the manuscript; they stop if a headline value and its table entry differ.

The orchestration scripts document the archived run. They were not run again from a clean download.

## Scripts

| Script | Purpose |
|---|---|
| `train_lvp.py`, `models.py`, `train_ridge.py`, `train_cls.py`, `ssl_pretrain.py`, `train_rel.py` | training of one fold of a model |
| `select_winner.py` | selection of the configuration from validation errors only |
| `personalize.py` | fine-tuning on the baseline recordings of the test dog |
| `eval_stream.py`, `eval_noise.py`, `eval_saliency.py`, `eval_rel.py`, `cls_delta.py`, `cal_extra.py`, `bench_latency.py` | streaming replay, robustness, occlusion, linear probes, forward-pass timing |
| `analyze_r1.py` | principal analysis: calibration tiers, reference-only predictors, change from baseline, fine-tuning, streaming replay |
| `analyze_master.py` | model development: sweep, ablations, robustness, transfer between series, classifiers |
| `amp_sens.py`, `delta_feat.py`, `delta_hybrid.py`, `controls_r1c.py`, `locked_r1c.py` | exploratory analyses of scale relative to baseline and their controls |

## Licence

Code: MIT (see `LICENSE`). The PhysioNet data remain under their own licence.
