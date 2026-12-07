import numpy as np
import tensorflow as tf


def predict_windows(model, windows, batch_size=256):
    tf.config.experimental.enable_tensor_float_32_execution(False)

    @tf.function(jit_compile=bool(tf.config.list_physical_devices("GPU")))
    def step(batch):
        return model(batch, training=False)

    outputs = []
    for start in range(0, len(windows), batch_size):
        batch = np.asarray(windows[start:start + batch_size])
        count = len(batch)
        if count < batch_size:
            batch = np.concatenate([batch, np.repeat(batch[-1:], batch_size - count, axis=0)])
        outputs.append(np.asarray(step(batch))[:count])
    return np.concatenate(outputs)
