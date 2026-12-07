import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
TRANSFORMERS = ("iTransformer", "PatchTST", "TimeXer", "Crossformer")
RECURRENT = {"LSTM": "lstm", "LSTM-A": "lstm_attention"}
MODELS = (*RECURRENT, "TCN", "TQNet", *TRANSFORMERS, "WOA-VMD")


def read(path):
    return json.loads(path.read_text())


def write(path, value, keep=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not keep or not path.exists():
        path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def score_files(output, by_lead):
    from training_pipeline import metrics

    records = read(DATA / "selected_parameters.json")
    writer = csv.writer(output)
    writer.writerow(("site", "model", "lead", "rmse", "mae", "r2"))
    for site, configurations in records.items():
        with np.load(ROOT / "checkpoints" / site / "test_predictions.npz") as reference:
            truth, origins = reference["actual"], reference["origins"]
            reference_prediction = reference["prediction"]
        for model in (*MODELS, "Proposed"):
            prediction = reference_prediction
            if model != "Proposed":
                with np.load(HERE / "predictions" / site / f"{model}.npz") as saved:
                    np.testing.assert_array_equal(origins, saved["origins"])
                    np.testing.assert_allclose(truth, saved["actual"], rtol=1e-7, atol=2e-6)
                    key = "prediction" if "prediction" in saved else "predicted"
                    prediction = saved[key]
            if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid forecasts for {site} {model}")
            pooled = metrics(truth, prediction)
            if model in configurations:
                np.testing.assert_allclose(list(pooled.values()), list(configurations[model]["metrics"].values()),
                                           rtol=1e-7, atol=1e-8)
            writer.writerow((site, model, "pooled", *pooled.values()))
            if by_lead:
                for h in range(truth.shape[1]):
                    writer.writerow((site, model, h + 1, *metrics(truth[:, h], prediction[:, h]).values()))


def execute(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def train(run, site, model, retune):
    record = read(DATA / "selected_parameters.json")[site][model]
    selected = {"parameters": record["parameters"]}
    if not (run / "data" / site / "X_train.npy").exists():
        raise FileNotFoundError("Prepare the shared arrays with the root run.py first.")
    if model in RECURRENT:
        from training_pipeline import configure_gpu, fit, test_inference, tune

        family = RECURRENT[model]
        configure_gpu()
        if retune:
            tune(run, site, family)
            selected = read(run / "studies" / site / family / "best_params.json")
        folder = run / "standard_recurrent" / site / family
        folder.mkdir(parents=True, exist_ok=True)
        model_obj, _ = fit(run, site, family, "standard", selected["parameters"], folder)
        test_inference(run, site, family, "standard", model_obj, folder)
    elif model == "TCN":
        write(run / "additional_config.json", read(DATA / "protocol_tcn.json"), keep=True)
        if retune:
            execute("keras_tcn/baseline_worker.py", "--run", run, "--site", site, "--family", "tcn", "--action", "tune")
        else:
            write(run / "studies" / site / "tcn" / "best_params.json", selected, keep=True)
        execute("keras_tcn/baseline_worker.py", "--run", run, "--site", site, "--family", "tcn", "--action", "final")
    elif model == "TQNet":
        sys.path.insert(0, str(HERE / "tqnet"))
        from tqnet_experiment import configure_gpu, final, tune

        configure_gpu()
        if retune:
            tune(run, site)
        else:
            write(run / "tqnet" / "studies" / site / "tqnet" / "best_params.json", selected, keep=True)
        final(run, site, "standard")
    elif model in TRANSFORMERS:
        source = HERE / "transformers"
        sources = [*source.glob("*.py"), *(source / "vendor").rglob("*.py")]
        write(run / "source_hashes.json", {str(p.relative_to(source)): digest(p) for p in sources}, keep=True)
        arrays = run / "data" / site
        job = dict(id=f"wind__{site}__{model}", domain="wind", site=site, model=model, data_run=str(run),
                   protected_inputs={str(p): digest(p) for p in arrays.iterdir() if p.suffix in {".npy", ".json"}})
        jobs_file = run / "jobs.json"
        jobs = read(jobs_file) if jobs_file.exists() else []
        write(jobs_file, [j for j in jobs if j["id"] != job["id"]] + [job])
        write(run / "protocol.json", read(DATA / "protocol_transformers.json"), keep=True)
        common_args = ("--run", run, "--job", job["id"])
        if retune:
            execute("transformers/worker.py", *common_args, "--action", "tune")
            selection_args = ()
        else:
            archive = run / "jobs" / "wind" / site / model / "archived_selection.json"
            write(archive, selected)
            selection_args = ("--archived-selection",)
        execute("transformers/worker.py", *common_args, "--action", "final", *selection_args)
    else:
        paper = read(DATA / "protocol_woa_vmd.json")
        write(run / "paper_config.json", {**paper, "source_run": str(run)}, keep=True)
        args = ("--run", run, "--site", site)
        if retune:
            execute("woa_vmd/woa.py", *args)
        else:
            sys.path.insert(0, str(HERE / "woa_vmd"))
            from common import load
            from woa import make_model

            folder = run / site / "woa"
            folder.mkdir(parents=True, exist_ok=True)
            tree_path = folder / "best_xgboost.json"
            if not tree_path.exists():
                x, y = load(run, site, "train")
                fitted = make_model(selected["parameters"])
                fitted.fit(x, y)
                fitted.save_model(tree_path)
                write(folder / "best_params.json", selected)
        execute("woa_vmd/prepare_components.py", *args)
        execute("woa_vmd/fit_modes.py", *args, "--memory", os.environ.get("WIND_GPU_MEMORY_MB", "8000"), "--serial")


def main():
    sys.path.insert(0, str(ROOT / "Experiment" / "Src"))
    parser = argparse.ArgumentParser(description="Wind speed benchmark reproduction")
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--by-lead", action="store_true")
    fit = commands.add_parser("train")
    fit.add_argument("--run", type=Path, required=True)
    fit.add_argument("--site", choices=tuple(read(DATA / "selected_parameters.json")), required=True)
    fit.add_argument("--model", choices=MODELS, required=True)
    fit.add_argument("--retune", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        score_files(sys.stdout, args.by_lead)
    else:
        train(args.run.resolve(), args.site, args.model, args.retune)


if __name__ == "__main__":
    main()
