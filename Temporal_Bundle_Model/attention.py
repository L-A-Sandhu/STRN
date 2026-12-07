from tensorflow import keras
from gated_fractional_wavelet_attention import (_AttentionBase,
    GatedFractionalWaveletAttention as _OriginalEnergy,
    GatedFractionalWaveletLuongFusionAttention as _OriginalFusion)
from .neuron import TemporalBundleNeuron, register

@register
class TemporalBundleAttention(_OriginalEnergy):
    def __init__(self,units=128,score="bahdanau",**kwargs):
        if score!="bahdanau":raise ValueError("Use TemporalBundleLuongFusionAttention for Luong")
        super().__init__(units=units,score=score,**kwargs)
    def build(self,input_shape):
        self.neuron=TemporalBundleNeuron(int(input_shape[-1]),self.memory,self.scales,
            base_activation=self.energy_activation,dtype=self.dtype_policy)
        self.neuron.build((None,int(input_shape[-1]),self.memory))
        _AttentionBase.build(self,input_shape)

@register
class TemporalBundleLuongFusionAttention(_OriginalFusion):
    def build(self,input_shape):
        self.neuron=TemporalBundleNeuron(self.units,self.memory,self.scales,
            base_activation=self.fusion_activation,dtype=self.dtype_policy)
        self.neuron.build((None,self.units,self.memory))
        _AttentionBase.build(self,input_shape)
        self.w_c.activation=keras.activations.linear

def Attention(units=128,score="bahdanau",**kwargs):
    if score not in ("bahdanau","luong"):raise ValueError(score)
    cls=TemporalBundleLuongFusionAttention if score=="luong" else TemporalBundleAttention
    return cls(units=units,score=score,**kwargs)
