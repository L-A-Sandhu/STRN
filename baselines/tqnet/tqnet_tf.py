from pathlib import Path
import sys,math
import numpy as np
import tensorflow as tf
from tensorflow import keras
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"Proposed_Model"))
from gated_fractional_wavelet_lstm import GatedFractionalWaveletNeuron

register=keras.utils.register_keras_serializable(package="TQNet")
def linear(units,fan_in,seed,name):
    bound=1/math.sqrt(fan_in)
    return keras.layers.Dense(units,
        kernel_initializer=keras.initializers.RandomUniform(-bound,bound,seed=seed),
        bias_initializer=keras.initializers.RandomUniform(-bound,bound,seed=seed+1),name=name)

@register
class ChannelAttention(keras.layers.Layer):
    """PyTorch MultiheadAttention conventions, embedding dimension = seq_len."""
    def __init__(self,embed_dim=96,num_heads=4,dropout=.5,seed=77,**kwargs):
        super().__init__(**kwargs)
        if embed_dim%num_heads:raise ValueError("seq_len must be divisible by heads")
        self.embed_dim=int(embed_dim);self.num_heads=int(num_heads)
        self.dropout=float(dropout);self.seed=int(seed)
        self.attention_dropout=keras.layers.Dropout(dropout,seed=seed+4)
    def build(self,input_shape):
        e=self.embed_dim
        self.in_proj_kernel=self.add_weight(name="in_proj_kernel",shape=(e,3*e),
             initializer=keras.initializers.GlorotUniform(seed=self.seed))
        self.in_proj_bias=self.add_weight(name="in_proj_bias",shape=(3*e,),initializer="zeros")
        self.out_proj_kernel=self.add_weight(name="out_proj_kernel",shape=(e,e),
             initializer=keras.initializers.RandomUniform(-1/math.sqrt(e),1/math.sqrt(e),seed=self.seed+2))
        self.out_proj_bias=self.add_weight(name="out_proj_bias",shape=(e,),initializer="zeros")
        super().build(input_shape)
    def call(self,inputs,training=None):
        query,key,value=inputs
        kq,kk,kv=tf.split(self.in_proj_kernel,3,axis=-1)
        bq,bk,bv=tf.split(self.in_proj_bias,3)
        q=query@kq+bq;k=key@kk+bk;v=value@kv+bv
        batch=tf.shape(q)[0];nq=tf.shape(q)[1];nk=tf.shape(k)[1]
        heads=self.num_heads;depth=self.embed_dim//heads
        def split(a,n):return tf.transpose(tf.reshape(a,[batch,n,heads,depth]),[0,2,1,3])
        q,k,v=split(q,nq),split(k,nk),split(v,nk)
        weights=tf.nn.softmax(tf.matmul(q,k,transpose_b=True)/math.sqrt(depth),axis=-1)
        weights=self.attention_dropout(weights,training=training)
        context=tf.transpose(tf.matmul(weights,v),[0,2,1,3])
        context=tf.reshape(context,[batch,nq,self.embed_dim])
        return context@self.out_proj_kernel+self.out_proj_bias
    def get_config(self):
        return {**super().get_config(),"embed_dim":self.embed_dim,"num_heads":self.num_heads,
                "dropout":self.dropout,"seed":self.seed}

@register
class TensorFlowTQNet(keras.Model):
    def __init__(self,seq_len=96,pred_len=12,enc_in=6,cycle=24,d_model=128,
                 dropout=.5,use_revin=True,proposed=False,memory=96,scales=(2,8,24,48),
                 seed=77,recompute=True,**kwargs):
        super().__init__(**kwargs)
        self.seq_len=int(seq_len);self.pred_len=int(pred_len);self.enc_in=int(enc_in)
        self.cycle=int(cycle);self.d_model=int(d_model);self.dropout=float(dropout)
        self.use_revin=bool(use_revin);self.proposed=bool(proposed)
        self.memory=int(memory);self.scales=tuple(scales);self.seed=int(seed);self.recompute=bool(recompute)
        self.temporal_query=self.add_weight(name="temporal_query",shape=(cycle,enc_in),initializer="zeros")
        self.channel_attention=ChannelAttention(seq_len,4,.5,seed=seed+10,name="channel_aggregator")
        self.input_proj=linear(d_model,seq_len,seed+20,"input_projection")
        self.dense1=linear(d_model,d_model,seed+30,"mlp_1")
        self.dense2=linear(d_model,d_model,seed+40,"mlp_2")
        self.head_dropout=keras.layers.Dropout(dropout,seed=seed+50,name="output_dropout")
        self.output_proj=linear(pred_len,d_model,seed+60,"output_projection")
        if proposed:
            self.neuron1=GatedFractionalWaveletNeuron(d_model,memory,scales,base_activation="gelu",name="gfw_activation_1")
            self.neuron2=GatedFractionalWaveletNeuron(d_model,memory,scales,base_activation="gelu",name="gfw_activation_2")
    def build(self,input_shape):
        self.channel_attention.build([(None,self.enc_in,self.seq_len)]*3)
        self.input_proj.build((None,self.enc_in,self.seq_len))
        self.dense1.build((None,self.enc_in,self.d_model));self.dense2.build((None,self.enc_in,self.d_model))
        self.output_proj.build((None,self.enc_in,self.d_model))
        if self.proposed:
            self.neuron1.build((None,self.d_model,self.memory))
            self.neuron2.build((None,self.d_model,self.memory))
        super().build(input_shape)
    def _temporal_activation(self,inputs,neuron,training):
        # B,C,T,D -> (B*C),T,D: time is never the channel or latent axis.
        shape=tf.shape(inputs)
        values=tf.reshape(inputs,[shape[0]*shape[1],shape[2],self.d_model])
        if self.recompute and training:
            values=tf.recompute_grad(neuron.apply_sequence)(values)
        else:values=neuron.apply_sequence(values)
        return tf.reshape(values,[shape[0],shape[1],shape[2],self.d_model])
    def _last_activation(self,values):
        # Only the final second-activation response is consumed. Avoid
        # computing its other 95 responses; the operator is unchanged.
        indices=tf.maximum(tf.range(self.seq_len-self.memory,self.seq_len),0)
        last_history=tf.gather(values,indices,axis=2)
        batch=tf.shape(values)[0]
        history=tf.reshape(tf.transpose(last_history,[0,1,3,2]),[-1,self.d_model,self.memory])
        def response(a):
            return self.neuron2.apply_prepared(a,self.neuron2.phi(a),self.neuron2.prepare_kernels())
        result=tf.recompute_grad(response)(history) if self.recompute else response(history)
        return tf.reshape(result,[batch,tf.shape(values)[1],self.d_model])

    def _prefix_embeddings(self,raw,query,complete,training):
        # Native attention/projection on each observed prefix, zero-masking the future.
        batch=tf.shape(raw)[0];length=self.seq_len;channels=self.enc_in
        mask=tf.range(length)[None,:]<=tf.range(length)[:,None]
        counts=tf.cast(tf.range(1,length+1),raw.dtype)[None,:,None]
        if self.use_revin:
            centered=raw-raw[:,:1,:]
            sums=tf.cumsum(centered,axis=1)
            square_sums=tf.cumsum(centered**2,axis=1)
            means=sums/counts+raw[:,:1,:]
            variances=tf.maximum(square_sums-sums**2/counts,0.)/tf.maximum(counts-1,1.)+1e-5
            prefixes=(raw[:,None,:,:]-means[:,:,None,:])/tf.sqrt(variances[:,:,None,:])
        else:prefixes=tf.broadcast_to(raw[:,None,:,:],[batch,length,length,channels])
        prefixes=tf.where(mask[None,:,:,None],prefixes,tf.zeros_like(prefixes))
        values=tf.reshape(tf.transpose(prefixes,[0,1,3,2]),[batch*length,channels,length])
        prefix_queries=query[:,None,:,:]*tf.cast(mask[None,:,None,:],query.dtype)
        prefix_queries=tf.reshape(prefix_queries,[batch*length,channels,length])
        information=self.channel_attention([prefix_queries,values,values],training=training)
        embedded=self.input_proj(values+information)
        embedded=tf.transpose(tf.reshape(embedded,[batch,length,channels,self.d_model]),[0,2,1,3])
        # Keep the exact native complete-window computation at the final position.
        return tf.concat([embedded[:,:,:-1,:],complete[:,:,None,:]],axis=2)

    def call(self,inputs,training=None):
        return self._forward(inputs,training=training)

    def forecast_wind(self,inputs,training=None):
        return self._forward(inputs,training=training,target_channel=self.enc_in-1)

    def _forward(self,inputs,training=None,target_channel=None):
        x=tf.cast(inputs["history"],tf.float32)
        raw_x=x
        cycle_index=tf.cast(inputs["cycle_index"],tf.int32)
        if self.use_revin:
            mean=tf.reduce_mean(x,axis=1,keepdims=True)
            # torch.var defaults to correction=1 (sample variance).
            variance=tf.reduce_sum(tf.square(x-mean),axis=1,keepdims=True)/(self.seq_len-1)+1e-5
            x=(x-mean)/tf.sqrt(variance)
        x_input=tf.transpose(x,[0,2,1])
        gather=(tf.reshape(cycle_index,[-1,1])+tf.range(self.seq_len)[None,:])%self.cycle
        query=tf.transpose(tf.gather(self.temporal_query,gather),[0,2,1])
        information=self.channel_attention([query,x_input,x_input],training=training)
        z=x_input+information
        embedded=self.input_proj(z)
        if not self.proposed:
            if target_channel is not None:embedded=embedded[:,target_channel:target_channel+1]
            hidden=tf.nn.gelu(self.dense1(embedded),approximate=False)
            hidden=tf.nn.gelu(self.dense2(hidden),approximate=False)
        else:
            prefixes=self._prefix_embeddings(raw_x,query,embedded,training)
            if target_channel is not None:
                prefixes=prefixes[:,target_channel:target_channel+1]
                embedded=embedded[:,target_channel:target_channel+1]
            first=self.dense1(prefixes)
            first=self._temporal_activation(first,self.neuron1,training)
            second=self.dense2(first)
            hidden=self._last_activation(second)
        combined=hidden+embedded
        if target_channel is None:
            dropped=self.head_dropout(combined,training=training)
        else:
            # Draw the SAME full-channel dropout mask as the native graph,
            # then keep the wind mask. This preserves RNG state/consumption.
            full_mask=self.head_dropout(tf.ones([tf.shape(x)[0],self.enc_in,self.d_model],combined.dtype),training=training)
            dropped=combined*full_mask[:,target_channel:target_channel+1]
            if self.use_revin:
                variance=variance[:,:,target_channel:target_channel+1]
                mean=mean[:,:,target_channel:target_channel+1]
        output=self.output_proj(dropped)
        output=tf.transpose(output,[0,2,1])
        if self.use_revin:output=output*tf.sqrt(variance)+mean
        return output
    def get_config(self):
        return {**super().get_config(),"seq_len":self.seq_len,"pred_len":self.pred_len,
                "enc_in":self.enc_in,"cycle":self.cycle,"d_model":self.d_model,"dropout":self.dropout,
                "use_revin":self.use_revin,"proposed":self.proposed,"memory":self.memory,
                "scales":list(self.scales),"seed":self.seed,"recompute":self.recompute}

@register
class WindTQNet(keras.Model):
    """Native all-channel TQNet; the task loss scores Wind_Speed_C only."""
    def __init__(self,**kwargs):
        core_keys=("seq_len","pred_len","enc_in","cycle","d_model","dropout","use_revin","proposed","memory","scales","seed","recompute")
        core_config={key:kwargs.pop(key) for key in core_keys if key in kwargs}
        super().__init__(**kwargs)
        self.core_config=core_config
        self.core=TensorFlowTQNet(**self.core_config,name="tqnet_core")
    def build(self,input_shape):
        self.core.build(input_shape);super().build(input_shape)
    def call(self,inputs,training=None):
        if self.core.proposed:return self.core.forecast_wind(inputs,training=training)[:,:,0]
        return self.core(inputs,training=training)[:,:,-1]
    def get_config(self):return {**super().get_config(),**self.core_config}

def build_model(proposed=False,d_model=128,dropout=.5,learning_rate=1e-4,seed=77):
    keras.utils.set_random_seed(seed)
    model=WindTQNet(proposed=proposed,d_model=d_model,dropout=dropout,seed=seed,
        name="proposed_tqnet" if proposed else "standard_tqnet")
    model({"history":tf.zeros([1,96,6]),"cycle_index":tf.zeros([1],tf.int32)})
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),loss="mse",jit_compile=True)
    return model

def transfer_pytorch_weights(torch_model,tf_model):
    """Transfer every common parameter for eval parity and neutral-path tests."""
    core=tf_model.core if isinstance(tf_model,WindTQNet) else tf_model
    state=torch_model.state_dict()
    def a(key):return state[key].detach().cpu().numpy()
    core.temporal_query.assign(a("temporalQuery"))
    attention=core.channel_attention
    attention.in_proj_kernel.assign(a("channelAggregator.in_proj_weight").T)
    attention.in_proj_bias.assign(a("channelAggregator.in_proj_bias"))
    attention.out_proj_kernel.assign(a("channelAggregator.out_proj.weight").T)
    attention.out_proj_bias.assign(a("channelAggregator.out_proj.bias"))
    for layer,prefix in ((core.input_proj,"input_proj"),(core.dense1,"model.0"),
                         (core.dense2,"model.2"),(core.output_proj,"output_proj.1")):
        layer.kernel.assign(a(prefix+".weight").T);layer.bias.assign(a(prefix+".bias"))
