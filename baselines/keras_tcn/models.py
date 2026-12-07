from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
sys.path.insert(0,str(ROOT/'Experiment/Src'))
sys.path.insert(0,str(ROOT/'Proposed_Model'))
import tensorflow as tf
from tensorflow import keras
from tcn import TCN
from activation_choices import activation,ACTIVATIONS
def suggest_tcn(trial):
 params=dict(nb_filters=trial.suggest_categorical('nb_filters',[16,32,64,128,256,512]),
  kernel_size=trial.suggest_categorical('kernel_size',[2,3,5,7]),
  nb_stacks=trial.suggest_categorical('nb_stacks',[1,2]),
  dilation_extra_levels=trial.suggest_categorical('dilation_extra_levels',[0,1]),
  dropout_rate=trial.suggest_float('dropout_rate',0.,.7),
  head_dropout=trial.suggest_float('head_dropout',0.,.7),
  activation=trial.suggest_categorical('activation',list(ACTIVATIONS)),
  use_layer_norm=trial.suggest_categorical('use_layer_norm',[False,True]))
 # Cover the entire96-hour input; tune one optional additional dilation level.
 depth=1
 while 1+2*(params['kernel_size']-1)*params['nb_stacks']*(2**depth-1)<96:depth+=1
 depth+=params['dilation_extra_levels'];params['dilations']=[2**i for i in range(depth)]
 return params
def build_tcn(input_shape=(96,6),horizon=12,seed=77,learning_rate=1e-4,jit_compile=True,compile_model=True,
 nb_filters=64,kernel_size=3,nb_stacks=1,dilations=(1,2,4,8,16,32),dropout_rate=0.,head_dropout=0.,
 activation='relu',use_layer_norm=False,dilation_extra_levels=0,**unused):
 keras.utils.set_random_seed(seed)
 inp=keras.Input(input_shape,name='history')
 # Same public layer and defaults as upstream. No proposed neuron or attention is inserted.
 x=TCN(nb_filters=nb_filters,kernel_size=kernel_size,nb_stacks=nb_stacks,dilations=tuple(dilations),
  padding='causal',use_skip_connections=True,dropout_rate=dropout_rate,return_sequences=False,
  activation=globals()['activation'](activation),kernel_initializer='he_normal',use_batch_norm=False,
  use_layer_norm=use_layer_norm,name='tcn')(inp)
 if head_dropout:x=keras.layers.Dropout(head_dropout,name='head_dropout')(x)
 out=keras.layers.Dense(horizon,name='forecast',dtype='float32')(x)
 model=keras.Model(inp,out,name='standard_tcn')
 if compile_model:model.compile(optimizer=keras.optimizers.Adam(learning_rate,beta_1=.9,beta_2=.999,epsilon=1e-7),loss='mse',jit_compile=jit_compile)
 return model
