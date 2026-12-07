from pathlib import Path
import sys
import tensorflow as tf
from tensorflow import keras
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/"Proposed_Model") not in sys.path:sys.path.insert(0,str(ROOT/"Proposed_Model"))
from activation_choices import activation
from gated_fractional_wavelet_lstm import GatedFractionalWaveletLSTM,register
from gated_fractional_wavelet_attention import _AttentionBase,GatedFractionalWaveletAttention,GatedFractionalWaveletLuongFusionAttention

@register
class ConventionalLSTM(keras.layers.Layer):
 """Standard i/f/g/o equations with independently configurable g and cell output."""
 def __init__(self,units,return_sequences=False,candidate_activation="tanh",state_activation="tanh",gate_activation="sigmoid",**kwargs):
  super().__init__(**kwargs)
  self.units=int(units);self.return_sequences=return_sequences
  self.candidate_activation=candidate_activation;self.state_activation=state_activation;self.gate_activation=gate_activation
  self.phi=activation(candidate_activation);self.state_phi=activation(state_activation);self.gate_phi=activation(gate_activation)
 def build(self,input_shape):
  u=self.units
  self.kernel=self.add_weight(name="kernel",shape=(int(input_shape[-1]),4*u),initializer="glorot_uniform")
  self.recurrent_kernel=self.add_weight(name="recurrent_kernel",shape=(u,4*u),initializer="orthogonal")
  self.bias=self.add_weight(name="bias",shape=(4*u,),initializer=keras.initializers.Constant([0.]*u+[1.]*u+[0.]*(2*u)))
  super().build(input_shape)
 def call(self,inputs):
  batch=tf.shape(inputs)[0];length=tf.shape(inputs)[1]
  h=tf.zeros([batch,self.units],inputs.dtype);c=tf.zeros_like(h)
  projected=tf.matmul(inputs,self.kernel)+self.bias
  outputs=tf.TensorArray(inputs.dtype,size=length)
  def step(t,h,c,out):
   i,f,g,o=tf.split(projected[:,t]+tf.matmul(h,self.recurrent_kernel),4,-1)
   c=self.gate_phi(f)*c+self.gate_phi(i)*self.phi(g)
   h=self.gate_phi(o)*self.state_phi(c)
   out=out.write(t,h)
   return t+1,h,c,out
  _,h,_,outputs=tf.while_loop(lambda t,*_:t<length,step,(0,h,c,outputs),
     parallel_iterations=1,maximum_iterations=inputs.shape[1] if inputs.shape[1] is not None else length)
  return tf.transpose(outputs.stack(),[1,0,2]) if self.return_sequences else h
 def compute_output_shape(self,shape):
  return (shape[0],shape[1],self.units) if self.return_sequences else (shape[0],self.units)
 def get_config(self):
  return {**super().get_config(),"units":self.units,"return_sequences":self.return_sequences,
    "candidate_activation":self.candidate_activation,"state_activation":self.state_activation,"gate_activation":self.gate_activation}

def load_model(model_name,input_shape=(96,6),horizon=12,*,units=32,layers=1,
 candidate_activation="tanh",state_activation="tanh",gate_activation="sigmoid",
 head_dropout=0.,attention_units=32,attention_score="bahdanau",
 attention_energy_activation="tanh",attention_fusion_activation="tanh",
 memory=96,scales=(2,8,24,48),checkpoint_steps=8,seed=77,learning_rate=1e-4,
 jit_compile=True,compile_model=True,**unused):
 proposed=model_name.startswith("proposed_")
 family=model_name.removeprefix("standard_").removeprefix("proposed_")
 if family not in ("lstm","lstm_attention"):raise ValueError(model_name)
 widths=[units]*layers if isinstance(units,int) else list(units)
 if len(widths)!=layers:raise ValueError("One width per recurrent layer is required")
 def choices(value):return [value]*layers if isinstance(value,str) else list(value)
 candidates,states,gates=map(choices,(candidate_activation,state_activation,gate_activation))
 if any(len(v)!=layers for v in (candidates,states,gates)):raise ValueError("One activation per layer required")
 keras.utils.set_random_seed(seed)
 x=inputs=keras.Input(input_shape,name="history")
 for i,u in enumerate(widths):
  options=dict(units=u,return_sequences=i<layers-1 or family=="lstm_attention",
    candidate_activation=candidates[i],state_activation=states[i],gate_activation=gates[i],
    name=f"recurrent_{i+1}")
  if proposed:x=GatedFractionalWaveletLSTM(memory=memory,scales=scales,checkpoint_steps=checkpoint_steps,**options)(x)
  else:x=ConventionalLSTM(**options)(x)
 if family=="lstm_attention":
  options=dict(units=attention_units,score=attention_score,
       energy_activation=attention_energy_activation,fusion_activation=attention_fusion_activation,name="attention")
  if not proposed:x=_AttentionBase(**options)(x)
  elif attention_score=="luong":x=GatedFractionalWaveletLuongFusionAttention(memory=memory,scales=scales,**options)(x)
  else:x=GatedFractionalWaveletAttention(memory=memory,scales=scales,**options)(x)
 if head_dropout:x=keras.layers.Dropout(head_dropout,name="head_dropout")(x)
 y=keras.layers.Dense(horizon,dtype="float32",name="forecast")(x)
 model=keras.Model(inputs,y,name=model_name)
 if compile_model:model.compile(optimizer=keras.optimizers.Adam(learning_rate),loss="mse",jit_compile=jit_compile)
 return model
class ModelLoader:
 def __init__(self,input_shape=(96,6),horizon=12,**defaults):
  self.defaults=dict(input_shape=input_shape,horizon=horizon,**defaults)
 def load(self,name,**kwargs):return load_model(name,**{**self.defaults,**kwargs})
 get_model=load
 __call__=load
