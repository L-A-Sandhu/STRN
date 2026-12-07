import tensorflow as tf
from tensorflow import keras
from .lstm import TemporalBundleLSTM
from .attention import Attention

def build_model(family="lstm_attention",input_shape=(96,6),horizon=12,*,units=32,layers=1,
    candidate_activation="tanh",state_activation="tanh",gate_activation="sigmoid",
    head_dropout=0.,attention_units=32,attention_score="bahdanau",
    attention_energy_activation="tanh",attention_fusion_activation="tanh",
    memory=96,scales=(2,8,24,48),checkpoint_steps=8,seed=77,
    learning_rate=1e-4,compile_model=True,jit_compile=False):
    if family not in ("lstm","lstm_attention"):raise ValueError(family)
    widths=[units]*layers if isinstance(units,int) else list(units)
    def expand(v):return [v]*layers if isinstance(v,str) else list(v)
    candidates,states,gates=map(expand,(candidate_activation,state_activation,gate_activation))
    if layers<1 or any(len(v)!=layers for v in (widths,candidates,states,gates)):
        raise ValueError("Supply one width and activation choice per recurrent layer")
    keras.utils.set_random_seed(seed)
    inputs=keras.Input(input_shape,name="history");x=inputs
    for i,u in enumerate(widths):
        x=TemporalBundleLSTM(u,memory=memory,scales=scales,checkpoint_steps=checkpoint_steps,
            return_sequences=i<layers-1 or family=="lstm_attention",
            candidate_activation=candidates[i],state_activation=states[i],gate_activation=gates[i],
            name=f"recurrent_{i+1}")(x)
    if family=="lstm_attention":
        x=Attention(units=attention_units,score=attention_score,memory=memory,scales=scales,
            energy_activation=attention_energy_activation,fusion_activation=attention_fusion_activation,
            name="attention")(x)
    if head_dropout:x=keras.layers.Dropout(head_dropout,name="head_dropout")(x)
    outputs=keras.layers.Dense(horizon,dtype="float32",name="forecast")(x)
    model=keras.Model(inputs,outputs,name="temporal_bundle_"+family)
    if compile_model:model.compile(optimizer=keras.optimizers.Adam(learning_rate),loss="mse",jit_compile=jit_compile)
    return model

def copy_retained_weights(source,target):
    """Copy retained full-B paths; no fitting or optimizer-state transfer."""
    def neuron(src,dst):
        if src.units!=dst.units or src.memory!=dst.memory or src.scales!=dst.scales:
            raise ValueError("Neuron dimensions/scales differ")
        for a,b in zip(src.wavelet_kernels,dst.wavelet_kernels):b.assign(a)
        dst.level_bank.assign(src.level_bank)
        h=src.units;blocks=[src.mix_kernel[:h]]
        for j in range(len(src.scales)):
            for k in (0,1):
                start=(1+3*j+k)*h;blocks.append(src.mix_kernel[start:start+h])
        dst.mix_kernel.assign(tf.concat(blocks,axis=0));dst.mix_bias.assign(src.mix_bias)
    for layer in target.layers:
        if not layer.weights:continue
        src=source.get_layer(layer.name)
        if isinstance(layer,TemporalBundleLSTM):
            for name in ("kernel","recurrent_kernel","bias"):getattr(layer,name).assign(getattr(src,name))
            neuron(src.neuron,layer.neuron)
        elif hasattr(layer,"neuron"):
            for name in ("luong_w","bahdanau_w1","bahdanau_w2","bahdanau_v","w_c"):
                if hasattr(layer,name):getattr(layer,name).set_weights(getattr(src,name).get_weights())
            neuron(src.neuron,layer.neuron)
        else:layer.set_weights(src.get_weights())
    return target
