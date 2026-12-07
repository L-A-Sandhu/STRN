# Wind speed benchmarks

This directory contains the implementations used for the nine benchmark columns in the paper's main comparison table, their selected settings, and their archived forecasts. All 54 baseline prediction files use the same 438 test windows per site as the proposed model.

| Models | Implementation |
| --- | --- |
| LSTM and standard recurrent–attention | [Shared TensorFlow training pipeline](../Experiment/Src/training_pipeline.py) and [model definitions](../Experiment/Src/model_loader.py) |
| TCN | [Keras TCN layer and benchmark wrapper](keras_tcn/), with the upstream layer from [commit 7576256](https://github.com/philipperemy/keras-tcn/tree/7576256b8b2a138b88ae2483b8616681686e424f) |
| TQNet | [TensorFlow implementation](tqnet/) adapted from [upstream TQNet](https://github.com/ACAT-SCUT/TQNet/tree/15e19cb23483ed52398566c4baa959168cfffa57) |
| iTransformer, PatchTST, TimeXer, and Crossformer | [Archived PyTorch implementations and training worker](transformers/). Upstream references are [iTransformer](https://github.com/thuml/iTransformer), [PatchTST](https://github.com/yuqinie98/PatchTST), [TimeXer](https://github.com/thuml/TimeXer), and [Crossformer](https://github.com/Thinklab-SJTU/Crossformer). |
| WOA–VMD | [Direct 12-hour adaptation](woa_vmd/) of the XGBoost and residual-correction method described in [the source paper](https://doi.org/10.1016/j.renene.2026.125708) |

The [saved settings](data/selected_parameters.json) preserve the architecture or tree settings used at each site. The [archived source hashes](data/archived_source_sha256.json) identify the source files before packaging. The packaged workers use the same model and training calculations with repository-relative paths.

## Recompute the reported scores

From the repository root after installing the main requirements:

```bash
python baselines/run.py verify > benchmark_scores.csv
python baselines/run.py verify --by-lead > benchmark_scores_by_lead.csv
```

These commands check forecast origin and target alignment, then compute pooled and optionally per-hour RMSE, MAE, and R² on the saved physical-unit predictions. They require no GPU or baseline checkpoint files.

## Retrain a baseline

Use one visible NVIDIA GPU for the training commands. Install the main requirements and the [additional benchmark dependencies](requirements.txt). The PyTorch runs used PyTorch 2.5.1 with CUDA 12.1. Use a fresh work directory for a new search.

```bash
python -m pip install -r requirements.txt -r baselines/requirements.txt
python run.py prepare --run ../benchmark-run
python baselines/run.py train --run ../benchmark-run --site cp_0342 --model iTransformer
```

Use `python baselines/run.py train --help` for the model and site identifiers. The command defaults to the archived settings. Add `--retune` to repeat the validation-based search before training. Baseline models save new predictions and metrics under the work directory.
