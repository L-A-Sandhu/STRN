import tensorflow as tf
from tensorflow import keras
from tensorflow import keras
ACTIVATIONS=("tanh","sigmoid","softsign","relu","leaky_relu","elu","gelu","swish","mish","softplus","linear")
@keras.utils.register_keras_serializable(package="GatedFractionalWavelet")
def leaky_relu_01(x):
    return tf.nn.leaky_relu(x,alpha=.1)
@keras.utils.register_keras_serializable(package="GatedFractionalWavelet")
def leaky_relu_fixed(x):
    return tf.nn.leaky_relu(x,alpha=.1)

def activation(name):
    if name=="leaky_relu":return leaky_relu_01
    if name not in ACTIVATIONS and name not in ("hard_sigmoid",):
        raise ValueError(f"Unknown activation {name}")
    if name=="leaky_relu":return leaky_relu_fixed
    return keras.activations.get(name)
