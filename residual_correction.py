import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from inference import predict_windows
from kernel_layer import ResidualKernel
from Temporal_Bundle_Model import build_model


WINDOWS = (6, 12, 24, 48, 95)
CONTEXT_PENALTIES = (None, 1e-3, 1e-2, 1e-1)
WIND_PENALTY = 1e-3
TOLERANCE = 1e-12


def features(wind, context):
    return np.c_[wind[:, -1], np.diff(wind.astype(np.float64), axis=1)[:, ::-1], context]


def select_correction(train, valid):
    x_train, y_train, base_train, anchor_train = train
    x_valid, y_valid, base_valid, anchor_valid = valid
    residual = y_train - base_train
    width, horizon = x_train.shape[1], y_train.shape[1]

    def candidate(columns, penalty=None, wind_count=None, anchor=False):
        target = y_train - anchor_train if anchor else residual
        center = target.mean(axis=0)
        values = x_train[:, columns]
        mean = values.mean(axis=0)
        scale = np.maximum(values.std(axis=0), 1e-8)
        design = (values - mean) / scale
        diagonal = np.full(len(columns), WIND_PENALTY)
        if penalty is not None:
            diagonal[wind_count:] = penalty
        matrix = design.T @ design / len(design) + np.diag(diagonal)
        coefficients = np.linalg.solve(matrix, design.T @ (target - center) / len(design))
        kernel = np.zeros((width, horizon))
        kernel[columns] = coefficients / scale[:, None]
        bias = center - mean @ kernel[columns]
        error = np.mean((base_valid + x_valid @ kernel + bias - y_valid) ** 2, axis=0)
        if anchor:
            error = np.mean((anchor_valid + x_valid @ kernel + bias - y_valid) ** 2, axis=0)
        return kernel, bias, error

    anchors = [(np.zeros((width, horizon)), np.zeros(horizon),
                np.mean((anchor_valid - y_valid) ** 2, axis=0)),
               candidate(np.arange(1), anchor=True), candidate(np.arange(13), anchor=True)]
    leads = np.arange(horizon)
    errors = np.stack([anchor[2] for anchor in anchors])
    anchor_ids = np.argmin(errors, axis=0)
    anchor_kernel = np.stack([a[0] for a in anchors])[anchor_ids, :, leads].T
    anchor_bias = np.stack([a[1] for a in anchors])[anchor_ids, leads]
    anchor_error = np.mean((base_valid + x_valid @ anchor_kernel + anchor_bias - y_valid) ** 2, axis=0)
    best = (anchor_kernel, anchor_bias, float(anchor_error.mean()))
    selected = {"increments": None, "context_penalty": None, "candidate_leads": []}
    for window in WINDOWS:
        for penalty in CONTEXT_PENALTIES:
            columns = np.arange(window + 1)
            if penalty is not None:
                columns = np.r_[columns, np.arange(96, width)]
            kernel, bias, error = candidate(columns, penalty, window + 1)
            use = error < anchor_error - TOLERANCE
            pooled = float(np.where(use, error, anchor_error).mean())
            if pooled < best[2] - TOLERANCE:
                best = np.where(use, kernel, anchor_kernel), np.where(use, bias, anchor_bias), pooled
                selected = {"increments": window, "context_penalty": penalty,
                            "candidate_leads": (leads[use] + 1).tolist()}
    return (*best, {**selected, "anchor_ids": anchor_ids.tolist()})


def fit_arc(run, site, backbone):
    release = Path(__file__).resolve().parent
    if backbone is None:
        trained = run / "trained" / site / "backbone"
        backbone = trained if (trained / "best.weights.h5").exists() else release / "checkpoints" / site / "backbone"
    conf = json.loads((backbone / "configuration.json").read_text())
    cfg = conf["protocol"]
    model = build_model("lstm_attention", **conf["parameters"], seed=cfg["seed"],
                        memory=cfg["memory"], scales=cfg["scales"],
                        checkpoint_steps=cfg["checkpoint_steps"], compile_model=False)
    model.load_weights(backbone / "best.weights.h5")
    model.trainable = False
    dense = model.get_layer("forecast")
    context_tensor = model.get_layer("attention").output
    encoder = keras.Model(model.input, context_tensor)
    dense_kernel, dense_bias = dense.get_weights()
    data = run / "data" / site

    def split(name):
        x = np.load(data / f"X_{name}.npy", mmap_mode="r")
        y = np.load(data / f"Y_{name}.npy").astype(np.float64)
        z = predict_windows(encoder, x)
        anchor = predict_windows(model, x).astype(np.float64)
        return features(x[:, :, 5], z), y, (z @ dense_kernel + dense_bias).astype(np.float64), anchor

    kernel, bias, loss, selection = select_correction(split("train"), split("valid"))
    correction = ResidualKernel(representation_width=int(context_tensor.shape[-1]), name="causal_residual_kernel")
    result = keras.Model(model.input, correction([model.input, context_tensor, model.output]))
    correction.set_weights([kernel.astype(np.float32), bias.astype(np.float32)])
    output = run / "trained" / site / "arc"
    output.mkdir(parents=True, exist_ok=True)
    result.save(output / "model.keras")
    np.savez_compressed(output / "kernel_parameters.npz", kernel=kernel, bias=bias)
    (output / "selection.json").write_text(json.dumps({**selection, "validation_mse": loss}, indent=2))
