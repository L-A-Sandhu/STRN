# Sustained–Transient Neurons for Wind Speed Prediction

TensorFlow implementation of *Sustained–Transient Neurons for Wind Speed Prediction with Progressive Training and Kinematics-Guided Residual Correction*. The model uses 96 hours of observed history to predict wind speed for the next 12 hours in a single forward pass. This repository provides the six site datasets, trained weights, archived test predictions, and hyperparameter searches needed to reproduce the proposed model’s results.

## Method

1. **Sustained–Transient Response Neuron (STRN).** Combines the current preactivation with local averages and learned, zero-sum temporal contrasts. STRN operates in the recurrent candidate update and in the attention stage. Each site uses one attention variant.
2. **Progressive Training (PT).** Ranks training windows by reference prediction error, introduces harder windows in stages, and directs extra practice toward persistent errors. The final stage uses the full training set.
3. **Analytical Residual Compensation (ARC).** Freezes the trained backbone and fits a regularized residual correction for each prediction horizon. The correction uses the latest wind speed, recent hourly changes, and the learned attention representation when selected by validation.

## Datasets and test results

The six records contain hourly wind speed at 2 m above ground from January 2018 through December 2023. Each site uses a chronological 80% training, 10% validation, and 10% test split. Forecast windows advance in 12-hour steps, and the scaling bounds come from that site’s training data. The released CSVs retain wind speed and the five timestamp fields used by the model. [National Solar Radiation Database](https://nsrdb.nlr.gov/) · [U.S. Department of Energy data catalog](https://catalog.data.gov/dataset/national-solar-radiation-database-nsrdb)

| Paper ID | Dataset ID | Location | RMSE (m/s) | MAE (m/s) | R² |
| :--- | :--- | :--- | ---: | ---: | ---: |
| D₁ | `cp_0342` | Port of Lázaro Cárdenas, Mexico | 0.737 | 0.515 | 0.630 |
| D₂ | `up_0208` | Guatemala City, Guatemala | 0.495 | 0.363 | 0.796 |
| D₃ | `up_0209` | Guatemala City, Guatemala | 0.414 | 0.311 | 0.821 |
| D₄ | `up_0215` | San Pedro Sula, Honduras | 0.166 | 0.123 | 0.568 |
| D₅ | `up_0216` | Managua, Nicaragua | 0.746 | 0.548 | 0.732 |
| D₆ | `up_0253` | Trujillo, Peru | 0.458 | 0.350 | 0.813 |

Scores pool all 12 prediction horizons after inverse scaling. Each `checkpoints/<site>/` directory includes the archived metrics, predictions, and forecast origins.

## Reproduce the saved predictions

Use Python 3.12. This repository stores model binaries with Git Large File Storage (Git LFS). Install Git LFS before cloning. Run `git lfs pull` from the repository root if the checkpoints have not been downloaded.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py verify --site cp_0342
```

Run `python run.py verify` for all six sites. Verification checks forecast origins and predictions against the archived test outputs. Set `CUDA_VISIBLE_DEVICES=-1` to run inference on a CPU.

## Tune and train a site

Tuning and backbone training use one visible NVIDIA GPU. On Linux, install the TensorFlow CUDA dependencies with `python -m pip install "tensorflow[and-cuda]==2.19.0"`. Use an output directory with room for generated arrays and checkpoints.

```bash
python run.py prepare --run ../wind-run
python run.py tune --run ../wind-run --site cp_0342
python run.py train --run ../wind-run --site cp_0342
python run.py fit-arc --run ../wind-run --site cp_0342
```

TPE runs 20 trials per site on the standard recurrent–attention backbone. The proposed backbone uses the settings selected by validation mean squared error. Omit `tune` to reuse the archived settings. ARC fits on training residuals and selects correction settings by validation mean squared error. The original rollout checked held-out RMSE at `cp_0342` against the earlier correction before proceeding to the other five sites.

## Benchmark reproduction

The [benchmark guide](baselines/README.md) provides the nine baseline implementations, selected settings, archived forecasts, and commands to rebuild the comparison scores or retrain a baseline.

## Repository contents

| Path | Contents |
| --- | --- |
| [`datasets/`](datasets/) | Six hourly site records |
| [`checkpoints/`](checkpoints/) | Per-site deployment and backbone artifacts, including scalers, correction weights, and test predictions |
| [`tpe/`](tpe/) | Six Optuna study databases, trial histories, and selected per-site settings |
| [`Temporal_Bundle_Model/`](Temporal_Bundle_Model/) | STRN and recurrent–attention implementations |
| [`Experiment/Src/`](Experiment/Src/) | Data preparation, [TPE search space](Experiment/Src/experiment_config.py), and Progressive Training |
| [`run.py`](run.py) · [`residual_correction.py`](residual_correction.py) | Command-line workflow and ARC fitting |

## Citation and attribution
