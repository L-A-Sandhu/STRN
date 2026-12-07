import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent
SITES = ("cp_0342", "up_0208", "up_0209", "up_0215", "up_0216", "up_0253")
sys.path.insert(0, str(ROOT / "Experiment" / "Src"))

from data_loader import WindDatasetLoader
from experiment_config import SETTINGS, SPACE
from training_pipeline import configure_gpu, metrics, prepare, tune


def read(path):
    return json.loads(path.read_text())


def verify(site, batch_size):
    from tensorflow import keras
    import Temporal_Bundle_Model
    import kernel_layer
    from inference import predict_windows

    folder = ROOT / "checkpoints" / site
    loader = WindDatasetLoader(ROOT / "datasets")
    data = loader.load()[site]
    metadata = next(info for info in loader.dataset_info_ if info["id"] == site)
    scaler = read(folder / "scaler.json")
    np.testing.assert_allclose([data.Min, data.Max], [scaler["Min"], scaler["Max"]])
    model = keras.models.load_model(folder / "model.keras", compile=False)
    scaled = predict_windows(model, data.X_test, batch_size)
    prediction = scaled.astype(np.float64) * (data.Max - data.Min) + data.Min
    with np.load(folder / "test_predictions.npz") as reference:
        np.testing.assert_array_equal(metadata["origins"]["test"], reference["origins"])
        np.testing.assert_allclose(data.Y_test.astype(float) * (data.Max - data.Min) + data.Min,
                                   reference["actual"], atol=2e-6, rtol=1e-6)
        key = "prediction" if "prediction" in reference else "predicted"
        np.testing.assert_allclose(prediction, reference[key], atol=5e-4, rtol=1e-4)
        return metrics(reference["actual"], prediction)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify")
    check.add_argument("--site", choices=SITES)
    check.add_argument("--batch-size", type=int, default=256)
    prep = commands.add_parser("prepare")
    prep.add_argument("--run", required=True, type=Path)
    for name in ("tune", "train", "fit-arc"):
        command = commands.add_parser(name)
        command.add_argument("--site", choices=SITES, required=True)
        command.add_argument("--run", required=True, type=Path)
        if name == "fit-arc":
            command.add_argument("--backbone", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        if args.batch_size < 1:
            parser.error("Batch size must be positive.")
        sites = (args.site,) if args.site else SITES
        for site in sites:
            print(site, json.dumps(verify(site, args.batch_size)), flush=True)
    elif args.command == "prepare":
        run = args.run.resolve()
        manifest = prepare(run, ROOT / "datasets")
        (run / "config.json").write_text(json.dumps({**SETTINGS, "search_space": SPACE}, indent=2))
        print("Prepared", ", ".join(manifest["datasets"]))
    elif args.command == "tune":
        configure_gpu()
        tune(args.run.resolve(), args.site, "lstm_attention")
    elif args.command == "train":
        from training import train
        configure_gpu()
        train(args.run.resolve(), args.site)
    elif args.command == "fit-arc":
        from residual_correction import fit_arc
        fit_arc(args.run.resolve(), args.site, args.backbone)


if __name__ == "__main__":
    main()
