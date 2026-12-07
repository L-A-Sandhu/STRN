import numpy as np
import tensorflow as tf
from tensorflow import keras
from activation_choices import activation
register=keras.utils.register_keras_serializable(package="TemporalBundle")

@register
class TemporalBundleNeuron(keras.layers.Layer):
    """Histories (batch, channels, memory) -> (batch, channels).

    Kernels are stored oldest first. There is no fractional correction,
    activity controller or filter/activation interaction branch.
    """
    def __init__(self,units,memory=96,scales=(2,8,24,48),base_activation="tanh",**kwargs):
        super().__init__(**kwargs)
        self.units=int(units);self.memory=int(memory);self.scales=tuple(int(s) for s in scales)
        if self.units<1 or not self.scales or any(s<1 or 2*s>self.memory for s in self.scales):
            raise ValueError("Positive units/scales required; 2*scale must fit memory")
        self.base_activation=base_activation;self.phi=activation(base_activation)

    def build(self,input_shape):
        if tuple(input_shape[-2:])!=(self.units,self.memory):
            raise ValueError("Expected (batch,units,memory)")
        h,m,count=self.units,self.memory,len(self.scales)
        self.wavelet_kernels=[];levels=np.zeros((count,m),np.float32)
        for j,s in enumerate(self.scales):
            haar=np.tile(np.r_[np.full(s,-1/s),np.full(s,1/s)],(h,1))
            self.wavelet_kernels.append(self.add_weight(name=f"wavelet_kernel_{j}",shape=(h,2*s),
                initializer=keras.initializers.Constant(haar),autocast=False))
            levels[j,-2*s:]=1/(2*s)
        self.level_bank=self.add_weight(name="level_bank",shape=levels.shape,
            initializer=keras.initializers.Constant(levels),trainable=False,autocast=False)
        mixer=np.zeros(((1+2*count)*h,h),np.float32);mixer[:h]=np.eye(h)
        for j in range(count):
            for k in range(2):
                start=(1+2*j+k)*h;mixer[start:start+h]=np.eye(h)*(.05/count)
        self.mix_kernel=self.add_weight(name="mix_kernel",shape=mixer.shape,
            initializer=keras.initializers.Constant(mixer))
        self.mix_bias=self.add_weight(name="mix_bias",shape=(h,),initializer="zeros")
        super().build(input_shape)

    def prepare_kernels(self):
        banks=[]
        for kernel,s in zip(self.wavelet_kernels,self.scales):
            kernel=tf.cast(kernel,tf.float32)
            centered=kernel-tf.reduce_mean(kernel,axis=-1,keepdims=True)
            banks.append(tf.pad(centered,[[0,0],[self.memory-2*s,0]]))
        return tf.stack(banks)

    def apply_prepared(self,history_a,history_z,banks,parameters=None):
        # history_z is accepted for compatibility with shared attention masking.
        # The compact operator does not filter an activated history.
        if parameters is None:
            parameters=(self.level_bank,self.mix_kernel,self.mix_bias)
        level_bank,mix_kernel,mix_bias=parameters
        a=tf.cast(history_a,tf.float32)
        levels=tf.einsum("bhm,sm->bsh",a,tf.cast(level_bank,tf.float32))
        details=tf.einsum("bhm,shm->bsh",a,banks)
        paths=tf.stack([self.phi(levels),self.phi(details)],axis=2)
        paths=tf.reshape(paths,[tf.shape(a)[0],2*len(self.scales)*self.units])
        features=tf.concat([self.phi(a[:,:,-1]),paths],axis=-1)
        return tf.matmul(tf.cast(features,history_a.dtype),tf.cast(mix_kernel,history_a.dtype))+tf.cast(mix_bias,history_a.dtype)

    def _filter(self,values,banks):
        shape=tf.shape(values)
        prefix=tf.broadcast_to(values[:,:1,:],[shape[0],self.memory-1,self.units])
        padded=tf.concat([prefix,values],axis=1)[:,None,:,:]
        kernel=tf.transpose(banks,[2,1,0])[None,:,:,:]
        filtered=tf.nn.depthwise_conv2d(padded,kernel,[1,1,1,1],padding="VALID")
        filtered=tf.reshape(filtered,[shape[0],shape[1],self.units,tf.shape(banks)[0]])
        return tf.transpose(filtered,[0,1,3,2])

    def apply_sequence(self,inputs):
        a=tf.cast(inputs,tf.float32)
        banks=self.prepare_kernels()
        levels=tf.broadcast_to(tf.cast(self.level_bank,tf.float32)[:,None,:],
                               [len(self.scales),self.units,self.memory])
        # One depthwise convolution computes level and detail paths together.
        filtered=self._filter(a,tf.concat([levels,banks],axis=0))
        level,detail=tf.split(filtered,2,axis=2)
        paths=tf.stack([self.phi(level),self.phi(detail)],axis=3)
        paths=tf.reshape(paths,[tf.shape(a)[0],tf.shape(a)[1],2*len(self.scales)*self.units])
        features=tf.concat([self.phi(a),paths],axis=-1)
        return tf.matmul(tf.cast(features,inputs.dtype),tf.cast(self.mix_kernel,inputs.dtype))+tf.cast(self.mix_bias,inputs.dtype)

    def call(self,inputs):
        return self.apply_prepared(inputs,None,self.prepare_kernels())

    def get_config(self):
        return {**super().get_config(),"units":self.units,"memory":self.memory,
                "scales":list(self.scales),"base_activation":self.base_activation}
