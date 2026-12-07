import tensorflow as tf
from tensorflow import keras
from activation_choices import activation
from .neuron import TemporalBundleNeuron, register

@register
class TemporalBundleLSTM(keras.layers.Layer):
    """Sequence layer, (B,T,D) -> (B,H) or (B,T,H).

    Gates and c/h equations are standard. Only candidate g is replaced.
    Temporal histories reset on every call. Optional initial_state is [h,c];
    return_state returns (output,h,c), not a streaming temporal cache.
    """
    def __init__(self, units, memory=96, scales=(2, 8, 24, 48),
                 return_sequences=False, return_state=False, unit_forget_bias=True, checkpoint_steps=0,
                 candidate_activation="tanh",state_activation="tanh",gate_activation="sigmoid", **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.memory = int(memory)
        self.scales = tuple(scales)
        self.return_sequences = bool(return_sequences)
        self.return_state = bool(return_state)
        self.unit_forget_bias = bool(unit_forget_bias)
        self.candidate_activation=candidate_activation
        self.state_activation=state_activation
        self.gate_activation=gate_activation
        self.phi=activation(candidate_activation)
        self.state_phi=activation(state_activation)
        self.gate_phi=activation(gate_activation)
        self.checkpoint_steps = int(checkpoint_steps)
        if self.checkpoint_steps < 0: raise ValueError('checkpoint_steps must be nonnegative')
        self.supports_masking = True
        self.neuron = TemporalBundleNeuron(units, memory, scales, base_activation=candidate_activation, dtype=self.dtype_policy)

    def build(self, input_shape):
        if len(input_shape) != 3 or input_shape[-1] is None:
            raise ValueError("Expected (batch,time,known_input_features).")
        h = self.units
        self.kernel = self.add_weight(name="kernel", shape=(input_shape[-1], 4*h), initializer="glorot_uniform")
        self.recurrent_kernel = self.add_weight(name="recurrent_kernel", shape=(h, 4*h), initializer="orthogonal")
        bias = [0.]*h + [float(self.unit_forget_bias)]*h + [0.]*(2*h)
        self.bias = self.add_weight(name="bias", shape=(4*h,), initializer=keras.initializers.Constant(bias))
        self.neuron.build((None, h, self.memory))
        super().build(input_shape)

    def call(self, inputs, mask=None, training=None, initial_state=None):
        if self.checkpoint_steps:
            return self._checkpointed_call(inputs,mask,initial_state)
        batch = tf.shape(inputs)[0]
        timesteps = tf.shape(inputs)[1]
        tf.debugging.assert_positive(timesteps, message="A sequence must contain at least one step.")
        h = tf.zeros([batch, self.units], inputs.dtype)
        c = tf.zeros_like(h)
        if initial_state is not None:
            h, c = [tf.cast(v, inputs.dtype) for v in initial_state]
        history = tf.zeros([batch, self.units, self.memory], inputs.dtype)
        seen = tf.zeros([batch], tf.bool)
        # Full-window projection and temporal banks are outside the recurrent loop.
        projected = tf.matmul(inputs, self.kernel)+self.bias
        banks = self.neuron.prepare_kernels()
        outputs = tf.TensorArray(inputs.dtype, size=timesteps if self.return_sequences else 0)
        def step(t, h, c, history, seen, outputs):
            gates = projected[:, t]+tf.matmul(h, self.recurrent_kernel)
            i, f, a, o = tf.split(gates, 4, -1)
            new_history = tf.where(seen[:, None, None],
                tf.concat([history[:, :, 1:], a[:, :, None]], -1),
                a[:, :, None]+tf.zeros_like(history))
            g = self.neuron.apply_prepared(new_history, None, banks)
            new_c = self.gate_phi(f)*c+self.gate_phi(i)*g
            new_h = self.gate_phi(o)*self.state_phi(new_c)
            valid = tf.ones([batch], tf.bool) if mask is None else tf.cast(mask[:, t], tf.bool)
            h = tf.where(valid[:, None], new_h, h)
            c = tf.where(valid[:, None], new_c, c)
            history = tf.where(valid[:, None, None], new_history, history)
            seen = tf.logical_or(seen, valid)
            if self.return_sequences:
                outputs = outputs.write(t, h)
            return t+1, h, c, history, seen, outputs
        _, h, c, _, _, outputs = tf.while_loop(
            lambda t, *_: t < timesteps, step,
            (0, h, c, history, seen, outputs), parallel_iterations=1,
            maximum_iterations=inputs.shape[1] if inputs.shape[1] is not None else tf.shape(inputs)[1])
        result = tf.transpose(outputs.stack(), [1, 0, 2]) if self.return_sequences else h
        return (result, h, c) if self.return_state else result

    def _checkpointed_call(self, inputs, mask=None, initial_state=None):
        """Recompute short recurrent chunks in backprop to bound activation memory."""
        batch = tf.shape(inputs)[0]
        time = tf.shape(inputs)[1]
        width, memory, size = self.units, self.memory, self.checkpoint_steps
        count = (time+size-1)//size
        h = tf.zeros([batch, width], inputs.dtype)
        c = tf.zeros_like(h)
        if initial_state is not None:
            h, c = [tf.cast(v, inputs.dtype) for v in initial_state]
        state = tf.concat([h, c, tf.zeros([batch, width*memory+1], inputs.dtype)], -1)
        projected = tf.matmul(inputs, self.kernel)+self.bias
        extra = count*size-time
        projected = tf.pad(projected, [[0,0],[0,extra],[0,0]])
        projected = tf.reshape(projected, [batch,count,size,4*width])
        valid = tf.ones([batch,time], inputs.dtype) if mask is None else tf.cast(mask,inputs.dtype)
        valid = tf.reshape(tf.pad(valid, [[0,0],[0,extra]]), [batch,count,size])
        base = self.neuron.prepare_kernels()
        recurrent = tf.convert_to_tensor(self.recurrent_kernel)
        parameters = tuple(tf.cast(v,tf.float32) for v in (
            self.neuron.level_bank,self.neuron.mix_kernel,self.neuron.mix_bias))

        def chunk(packed, p, active, recurrent, base, *parameters):
            h,c,flat,seen = tf.split(packed,[width,width,width*memory,1],axis=-1)
            history = tf.reshape(flat,[batch,width,memory])
            values = tf.TensorArray(inputs.dtype,size=size)
            def inner(t,h,c,history,seen,values):
                i,f,a,o = tf.split(p[:,t]+tf.matmul(h,recurrent),4,-1)
                candidate_history = tf.where(seen[:,:,None]>0,
                    tf.concat([history[:,:,1:],a[:,:,None]],-1),
                    a[:,:,None]+tf.zeros_like(history))
                g = self.neuron.apply_prepared(candidate_history,None,base,parameters)
                new_c = self.gate_phi(f)*c+self.gate_phi(i)*g
                new_h = self.gate_phi(o)*self.state_phi(new_c)
                keep = active[:,t,None]>0
                h = tf.where(keep,new_h,h)
                c = tf.where(keep,new_c,c)
                history = tf.where(keep[:,:,None],candidate_history,history)
                seen = tf.maximum(seen,active[:,t,None])
                return t+1,h,c,history,seen,values.write(t,h)
            _,h,c,history,seen,values = tf.while_loop(
                lambda t,*_: t<size,inner,(0,h,c,history,seen,values),
                maximum_iterations=size,parallel_iterations=1)
            packed = tf.concat([h,c,tf.reshape(history,[batch,width*memory]),seen],-1)
            return packed,tf.transpose(values.stack(),[1,0,2])

        recompute = tf.recompute_grad(chunk)
        output = tf.TensorArray(inputs.dtype,size=count)
        def outer(t,state,output):
            state,values = recompute(state,projected[:,t],valid[:,t],recurrent,base,*parameters)
            return t+1,state,output.write(t,values)
        bound = ((inputs.shape[1]+size-1)//size) if inputs.shape[1] is not None else count
        _,state,output = tf.while_loop(lambda t,*_:t<count,outer,(0,state,output),
                                      maximum_iterations=bound,parallel_iterations=1)
        h,c,_,_ = tf.split(state,[width,width,width*memory,1],-1)
        result = h
        if self.return_sequences:
            stacked = tf.transpose(output.stack(),[1,0,2,3])
            result = tf.reshape(stacked,[batch,count*size,width])[:,:time]
        return (result,h,c) if self.return_state else result

    def compute_output_shape(self, input_shape):
        shape = (input_shape[0], input_shape[1], self.units) if self.return_sequences else (input_shape[0], self.units)
        return (shape, (input_shape[0], self.units), (input_shape[0], self.units)) if self.return_state else shape

    def compute_mask(self, inputs, mask=None):
        output_mask = mask if self.return_sequences else None
        return (output_mask, None, None) if self.return_state else output_mask

    def get_config(self):
        return {**super().get_config(), "units": self.units, "memory": self.memory, "scales": list(self.scales),
                "return_sequences": self.return_sequences, "return_state": self.return_state,
                "unit_forget_bias": self.unit_forget_bias, "checkpoint_steps":self.checkpoint_steps,
                "candidate_activation":self.candidate_activation,"state_activation":self.state_activation,"gate_activation":self.gate_activation}
