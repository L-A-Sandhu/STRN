import tensorflow as tf
from tensorflow import keras

@keras.utils.register_keras_serializable(package='CausalResidualKernel')
class ResidualKernel(keras.layers.Layer):
 def __init__(self,representation_width,horizon=12,**kwargs):
  super().__init__(**kwargs);self.representation_width=int(representation_width);self.horizon=int(horizon)
 def build(self,input_shape):
  self.kernel=self.add_weight(name='response_kernel',shape=(96+self.representation_width,self.horizon),initializer='zeros')
  self.bias=self.add_weight(name='response_bias',shape=(self.horizon,),initializer='zeros')
  super().build(input_shape)
 def call(self,inputs):
  history,representation,baseline=inputs
  wind=history[:,:,5]
  f=tf.concat([wind[:,-1:],tf.reverse(wind[:,1:]-wind[:,:-1],axis=[1]),representation],axis=-1)
  return baseline+tf.matmul(f,self.kernel)+self.bias
 def compute_output_shape(self,input_shape):return input_shape[2]
 def get_config(self):return {**super().get_config(),'representation_width':self.representation_width,'horizon':self.horizon}
