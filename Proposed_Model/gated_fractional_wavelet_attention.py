import tensorflow as tf
from tensorflow import keras
from activation_choices import activation
from gated_fractional_wavelet_lstm import GatedFractionalWaveletNeuron, register

# Adapted from https://github.com/philipperemy/keras-attention (Apache-2.0).
# Upstream authors: philipperemy, felixhao28. See LICENSE.keras-attention.
# Modified: Keras 3 serialization, masks, dynamic lengths, float32 softmax,
# optional score outputs and gated fractional-wavelet attention scoring.



@register
class _AttentionBase(keras.layers.Layer):
    """Repository-style many-to-one Luong/Bahdanau attention with masks."""
    def __init__(self, units=128, score="luong", return_attention_scores=False, energy_activation="tanh", fusion_activation="tanh", **kwargs):
        super().__init__(**kwargs)
        if score not in ("luong", "bahdanau"):
            raise ValueError("score must be 'luong' or 'bahdanau'.")
        self.energy_activation=energy_activation
        self.fusion_activation=fusion_activation
        self.energy_phi=activation(energy_activation)
        self.fusion_phi=activation(fusion_activation)
        self.units = int(units)
        self.score = score
        self.return_attention_scores = bool(return_attention_scores)
        self.supports_masking = True

    def build(self, input_shape):
        d = int(input_shape[-1])
        if self.score == "luong":
            self.luong_w = keras.layers.Dense(d, use_bias=False, dtype=self.dtype_policy)
            self.luong_w.build(input_shape)
        else:
            self.bahdanau_w1 = keras.layers.Dense(d, use_bias=False, dtype=self.dtype_policy)
            self.bahdanau_w2 = keras.layers.Dense(d, use_bias=False, dtype=self.dtype_policy)
            self.bahdanau_v = keras.layers.Dense(1, use_bias=False, dtype=self.dtype_policy)
            self.bahdanau_w1.build((input_shape[0], d))
            self.bahdanau_w2.build(input_shape)
            self.bahdanau_v.build(input_shape)
        self.w_c = keras.layers.Dense(self.units, use_bias=False, activation=self.fusion_phi, dtype=self.dtype_policy)
        self.w_c.build((input_shape[0], 2*d))
        super().build(input_shape)

    def _energy_activation(self, preactivation, mask):
        return self.energy_phi(preactivation)

    def _key_activation(self, preactivation, mask):
        return preactivation

    def call(self, inputs, mask=None, training=None):
        shape = tf.shape(inputs)
        valid = tf.ones(shape[:2], tf.bool) if mask is None else tf.cast(mask, tf.bool)
        tf.debugging.assert_equal(tf.reduce_all(tf.reduce_any(valid, axis=1)), True,
                                  message="Attention requires at least one unmasked step per sample.")
        positions = tf.broadcast_to(tf.range(shape[1])[None, :], shape[:2])
        last = tf.reduce_max(tf.where(valid, positions, -1), 1)
        query = tf.gather(inputs, last, batch_dims=1)
        if self.score == "luong":
            keys = self._key_activation(self.luong_w(inputs), mask)
            score = tf.einsum("bh,bth->bt", query, keys)
        else:
            preactivation = self.bahdanau_w1(query)[:, None, :]+self.bahdanau_w2(inputs)
            energy = self._energy_activation(preactivation, mask)
            score = tf.squeeze(self.bahdanau_v(energy), -1)
        # Softmax and context accumulation stay float32 under mixed precision.
        score = tf.where(valid, tf.cast(score, tf.float32), float("-inf"))
        weights = tf.nn.softmax(score, axis=1)
        context = tf.einsum("bt,bth->bh", weights, tf.cast(inputs, tf.float32))
        output = self.w_c(tf.concat([tf.cast(context, inputs.dtype), query], -1))
        return (output, weights) if self.return_attention_scores else output

    def compute_output_shape(self, input_shape):
        output = (input_shape[0], self.units)
        return (output, input_shape[:2]) if self.return_attention_scores else output

    def compute_mask(self, inputs, mask=None):
        return (None, None) if self.return_attention_scores else None

    def get_config(self):
        return {**super().get_config(), "units": self.units, "score": self.score,
                "return_attention_scores": self.return_attention_scores,"energy_activation":self.energy_activation,"fusion_activation":self.fusion_activation}


@register
class GatedFractionalWaveletAttention(_AttentionBase):
    """New neuron INSIDE attention scores; original values and fusion retained.

    Bahdanau: score_t = v^T N_GF(W1*query + W2*h_t).
    Luong:    score_t = query^T N_GF(W*h_t).
    N_GF is the same temporal neuron used in the LSTM candidate update.
    The nonlinear Luong-key variant is retained for reproducing legacy TPE
    checkpoints. New proposed Luong models use GatedFractionalWaveletLuongFusionAttention instead.
    The query is the last valid observed state: this pools an observed window,
    and is not causal autoregressive self-attention.
    """
    def __init__(self, units=128, score="bahdanau", memory=96, scales=(2, 8, 24, 48), **kwargs):
        super().__init__(units=units, score=score, **kwargs)
        self.memory = int(memory)
        self.scales = tuple(scales)

    def build(self, input_shape):
        self.neuron = GatedFractionalWaveletNeuron(int(input_shape[-1]), self.memory,
                                                  self.scales, base_activation=self.energy_activation, dtype=self.dtype_policy)
        self.neuron.build((None, int(input_shape[-1]), self.memory))
        super().build(input_shape)

    def _transform(self, projected, mask):
        if mask is None:
            return self.neuron.apply_sequence(projected)
        batch, time, channels = tf.unstack(tf.shape(projected))
        if mask is None:
            # Fast path: all source positions are valid; no scatter/cumsum needed.
            padding = tf.broadcast_to(projected[:, :1], [batch, self.memory-1, channels])
            padded = tf.concat([padding, projected], axis=1)
            windows = tf.signal.frame(padded, self.memory, 1, axis=1)
        else:
            # Compact valid states so arbitrary padding never enters histories.
            rank = tf.maximum(tf.cumsum(tf.cast(mask, tf.int32), axis=1)-1, 0)
            batch_index = tf.broadcast_to(tf.range(batch)[:, None], [batch, time])
            indices = tf.stack([batch_index, rank], -1)
            updates = tf.where(mask[:, :, None], projected, tf.zeros_like(projected))
            compact = tf.scatter_nd(tf.reshape(indices, [-1, 2]),
                                    tf.reshape(updates, [-1, channels]), [batch, time, channels])
            lags = tf.range(self.memory-1, -1, -1)
            history_indices = tf.maximum(rank[:, :, None]-lags, 0)
            windows = tf.gather(compact, history_indices, batch_dims=1)
        histories = tf.reshape(tf.transpose(windows, [0, 1, 3, 2]),
                               [batch*time, channels, self.memory])
        # All positions run in parallel, with a shared precomputed filter bank.
        output = self.neuron.apply_prepared(histories, self.neuron.phi(histories), self.neuron.prepare_kernels())
        return tf.reshape(output, [batch, time, channels])

    def _energy_activation(self, preactivation, mask):
        return self._transform(preactivation, mask)

    def _key_activation(self, preactivation, mask):
        return self._transform(preactivation, mask)

    def get_config(self):
        return {**super().get_config(), "memory": self.memory, "scales": list(self.scales)}


@register
class FaithfulLuongAttention(_AttentionBase):
    """Original linear Luong scores, softmax, context and tanh fusion.

    The recurrent layer may use the proposed neuron independently. This layer
    intentionally contains no temporal neuron in its linear key projection.
    """
    def __init__(self, units=128, score="luong", **kwargs):
        if score!="luong":
            raise ValueError("FaithfulLuongAttention requires score='luong'")
        super().__init__(units=units,score=score,**kwargs)


@register
class GatedFractionalWaveletLuongFusionAttention(_AttentionBase):
    """Original Luong scores with the proposed neuron at fusion.

    For every observed prefix 0:t, compute original Luong context C_t and
    u_t = W_c [C_t; h_t]. Apply the unchanged temporal neuron to u_0:T and
    return its last valid output. Removing the neuron's extra paths recovers
    original tanh fusion. No new query/key/value projection is introduced.
    """
    def __init__(self, units=128, score="luong", memory=96, scales=(2,8,24,48), **kwargs):
        if score!="luong":
            raise ValueError("Fusion attention requires score='luong'")
        super().__init__(units=units,score=score,**kwargs)
        self.memory=int(memory)
        self.scales=tuple(int(s) for s in scales)

    def build(self,input_shape):
        self.neuron=GatedFractionalWaveletNeuron(self.units,self.memory,self.scales,base_activation=self.fusion_activation,dtype=self.dtype_policy)
        self.neuron.build((None,self.units,self.memory))
        super().build(input_shape)
        # Keep the original fusion projection; replace only its tanh activation.
        self.w_c.activation=keras.activations.linear

    def _prefix_fusion(self,inputs,mask=None):
        shape=tf.shape(inputs)
        valid=tf.ones(shape[:2],tf.bool) if mask is None else tf.cast(mask,tf.bool)
        tf.debugging.assert_equal(tf.reduce_all(tf.reduce_any(valid,axis=1)),True,
                                  message="Attention needs an unmasked observed step")
        observed=tf.where(valid[:,:,None],inputs,tf.zeros_like(inputs))
        keys=self.luong_w(observed)
        scores=tf.cast(tf.matmul(observed,keys,transpose_b=True),tf.float32)
        positions=tf.range(shape[1])
        causal=positions[:,None]>=positions[None,:]
        allowed=causal[None,:,:]&valid[:,None,:]
        has_keys=tf.reduce_any(allowed,axis=-1,keepdims=True)
        masked=tf.where(allowed,scores,float("-inf"))
        safe_scores=tf.where(has_keys,masked,tf.zeros_like(masked))
        weights=tf.where(allowed,tf.nn.softmax(safe_scores,axis=-1),tf.zeros_like(scores))
        contexts=tf.matmul(weights,tf.cast(observed,tf.float32))
        fused=self.w_c(tf.concat([tf.cast(contexts,inputs.dtype),observed],axis=-1))
        last=tf.reduce_max(tf.where(valid,positions[None,:],-1),axis=1)
        return fused,weights,last

    def call(self,inputs,mask=None,training=None):
        fused,weights,last=self._prefix_fusion(inputs,mask)
        # Reuse exactly the existing neuron history and mask-compaction logic.
        transformed=GatedFractionalWaveletAttention._transform(self,fused,mask)
        output=tf.gather(transformed,last,batch_dims=1)
        final_weights=tf.gather(weights,last,batch_dims=1)
        return (output,final_weights) if self.return_attention_scores else output

    def get_config(self):
        return {**super().get_config(),"memory":self.memory,"scales":list(self.scales)}


def Attention(units=128,score="bahdanau",**kwargs):
    """Construct proposed attention at an existing activation position.

    Luong uses the temporal neuron at fusion; Bahdanau uses it in score tanh.
    Explicit GatedFractionalWaveletAttention(score="luong") remains available
    solely to reproduce legacy checkpoints.
    """
    layer=GatedFractionalWaveletLuongFusionAttention if score=="luong" else GatedFractionalWaveletAttention
    return layer(units=units,score=score,**kwargs)
