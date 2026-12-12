# Deep learning estimation of the left ventricular pressure waveform from an epicardial accelerometer in anaesthetised dogs: analysis code

Code and summary results of the second revision of the manuscript submitted to *Scientific Reports*. The first revision is release `v1.0-R1` of this repository.

## What changed in this release

- **Cohort.** Two dog identifiers of the public data set (MV19, MV20) share a 33 s segment of one recording.
  Both are excluded from the whole study. The source cohort of all analyses is 17 dogs and 117 recordings (`results/index.csv`),
  and every model was trained again.
- **Configuration.** The selection rule (lowest mean validation error in a one-seed sweep, with a margin of
  0.3 mmHg over the default) was applied to the 17-dog data. It selects the standard-width U-Net trained for
  120 epochs (`results/winner_validation_17dogs.json`, run prefix `ue120`). The configuration selected in the
  earlier versions (width x1.5, prefix `uwd`) is carried through the same analyses as a sensitivity analysis.
- **One start of scoring for the principal results.** The waveform results of the networks in `analyze_r1.py` and the beat-agreement and
  change-from-baseline results of `analyze_r1.py` and of the exploratory scripts score samples and beats from 4.096 s (sample 2048)
  of each recording, after the 2 s calibration window and the start-up of the streaming replay. A recording
  that serves as the reference of a dog contributes all its beats to the reference values. The validation
  errors of the sweep (overlapping windows) and the model-development analyses of `analyze_master.py`
  (whole recordings; 2644 windows for the end-to-end classifier and 2386 for the embedding probes; the ridge model, also where `analyze_r1.py` quotes it,
  scores the samples with complete lag context) do not use this rule. The
  exploratory scripts also export whole-recording waveform errors (`wave_mae` and per-dog waveform statistics in
  `hybrid_*.json`, `rel_*.json` and `locked.json`), which the manuscript does not use.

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
| `scripts_width15/` | overlay for the sensitivity analysis: only the scripts that differ when the width x1.5 configuration is the main model |
| `results/main_120epochs/` | summary statistics, beat-level and recording-level tables, figures: the numbers of the manuscript |
| `results/sensitivity_width15/` | the same for the sensitivity analysis |
| `results/index.csv`, `results/anchors.json` | the 117 recordings and the reference (anchor) recording of each dog |
| `results/run_manifest.csv` | the trained population models (`runs/`): test fold, validation dog, training dogs, seed, settings, validation and test error; classifier rows have no list of training dogs and no errors, ridge rows only the test fold, the test error and the test correlation; runs trained in units of the anchor recording give the validation error in those units. Fine-tuning used seeds 0 to 4 from the seed-42 model of each fold (seed 0 only from the transfer model; `personalize.py`), self-supervised pretraining seed 0 (`ssl_pretrain.py`) |
| `results/winner_validation_17dogs.json` | validation errors of the sweep and the selected configuration |
| `results/duplicate_scan.txt` | output of `check_duplicates.py` on all 130 canine recordings |

Figures are in the `figs/` folders of the result directories. `analyze_master.py` also draws earlier versions of
`fig_signals` and `fig_saliency` with outdated axis labels (acceleration in m/s2 instead of g; "beat onset"
instead of the dP/dt_max fiducial); they are superseded by those of `analysis_r1/figs/` and are not included.

`results/sensitivity_width15/winner.json` names the width x1.5 configuration because that directory was run
with it as main model; the record of the selection is `winner_validation_17dogs.json`.

## How the computation was run

The scripts are edited copies of those that ran: machine-specific paths are replaced by the work directory (`.`),
and comments, messages and one table heading are corrected.
They are run from a work directory that contains the scripts, the downloaded data in `data/` and an empty `logs/`.
Steps that the master scripts run through their `step` function print `FAILED` to the master log when they fail,
and the script continues; other commands have no such handling. `run1.sh` only tests whether
the output file of a task exists and redirects the output of the task to `logs/`; it adds no failure marker.
Check the logs before using results.
`train_cls.py` writes a temporary checkpoint to `/tmp`; all other paths to data and results are relative.
On a fresh checkout make the shell scripts executable (`chmod +x *.sh`).

1. The first work directory holds the scripts of `scripts/` with those of `scripts_width15/` copied over them.
   `prep.py` and `prep_rt.py` prepare all canine recordings (`prep/`). In the archived run the prepared signals
   of the first revision were linked instead of being prepared again. `check_duplicates.py` screens the downloaded
   recordings in `data/` for shared pressure segments.
2. `prep/index.csv` and `prep/anchors.json` are replaced by `results/index.csv` and `results/anchors.json`
   (17 dogs). The two queue builders (`make_queue_r2.py`, `make_queue_e120.py`) and the main analyses take
   the dogs from the index; `select_winner.py`, `export_manifest.py` and some summaries of the analysis scripts
   read the files present in `runs/` and `personal/`.
3. `make_queue_r2.py` and `master_r2.sh` run the sweep, the comparison models, the ablations, five seeds of the
   width x1.5 configuration and its analyses; `select_winner.py` writes the mean validation errors, the
   winner under the 0.3 mmHg rule and the queues of its further seeds.
   `make_queue_e120.py` and `master_e120.sh` run five seeds and the variants of the selected configuration
   (its transfer model between series is trained in step 4).
   `run1.sh` is the task wrapper: a queued task is skipped when its output file exists. `personalize.py` writes
   that file before its predictions, so after an interrupted fine-tuning run remove its JSON file, if present, before a restart.
   Streaming evaluations and analyses run again on a restart.
4. The analyses of the manuscript ran in a second work directory that links `runs/`, `personal/`, `ssl/`,
   `prep/` and `data/` of the first, holds the scripts of `scripts/` and a copy of
   `results/winner_validation_17dogs.json` named `winner.json`: `master_r2e.sh`, then `gbm_fix_r2e.sh`.
   `master_r2e.sh` also trains the transfer model (`ue120_acc_fMKall_s42`) and fine-tunes it with seed 0 in MK21, MK22 and MK23.
   The first invocation of the boosted probe in `master_r2e.sh` has no GPU and fails; `gbm_fix_r2e.sh` runs it
   with one and repeats `analyze_master.py`.
5. `export_manifest.py` writes `run_manifest.csv` (1655 runs, including the transfer model trained by
   `master_r2e.sh`). `rerun_analyses.sh <directory> <ue120|uwd>` repeats the CPU analyses except `cal_extra.py`.
6. `make_numbers_r2*.py` and `make_main_extra_r2.py` turn the result files into the numbers, tables and
   figures of the manuscript. `make_numbers_r2.py` and `make_main_extra_r2.py` stop if rows that are compared do not
   have the same beat counts, or if the checked statistics of row A of the streaming replay, the totals over states,
   the counts and CCCs of the plotted beats or the mean per-dog error differ from the tabulated results; some
   entries are copied without a cross-check.

The orchestration scripts document the archived run. They were not run again from a clean download.

## Scripts

| Script | Purpose |
|---|---|
| `models.py` | model definitions |
| `train_lvp.py`, `train_ridge.py`, `train_cls.py`, `ssl_pretrain.py`, `train_rel.py` | training of one fold of a model |
| `select_winner.py` | selection of the configuration from validation errors only |
| `personalize.py` | fine-tuning on the baseline recordings of the test dog |
| `eval_stream.py`, `eval_noise.py`, `eval_saliency.py`, `bench_latency.py` | streaming replay, robustness, occlusion, forward-pass timing |
| `eval_rel.py`, `cal_extra.py` | evaluation of the networks trained in units of the anchor recording; calibration variants |
| `cls_delta.py` | linear and boosted probes of the state on network embeddings |
| `analyze_r1.py` | principal analysis: calibration tiers, reference-only predictors, change from baseline, fine-tuning, streaming replay |
| `analyze_master.py` | model development: sweep, ablations, robustness, transfer between series, classifiers |
| `amp_sens.py`, `delta_feat.py`, `delta_hybrid.py`, `controls_r1c.py`, `locked_r1c.py` | exploratory analyses of scale relative to baseline and their controls |

## Licence

Code: MIT (see `LICENSE`). The PhysioNet data remain under their own licence.
