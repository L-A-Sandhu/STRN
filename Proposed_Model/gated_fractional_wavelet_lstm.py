import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from activation_choices import activation

register = keras.utils.register_keras_serializable(package="GatedFractionalWavelet")


@register
class GatedFractionalWaveletNeuron(keras.layers.Layer):
    """Map causal projected histories (batch, units, memory) to candidates.

    The last history entry is the current preactivation. Fractional orders are
    learned per unit/scale; the same activity-conditioned operator acts on a
    and tanh(a). No operation mixes the batch axis.
    """
    def __init__(self, units, memory=96, scales=(2, 8, 24, 48), base_activation="tanh", **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.memory = int(memory)
        self.scales = tuple(int(s) for s in scales)
        if self.units < 1 or not self.scales or any(s < 1 or 2*s > self.memory for s in self.scales):
            raise ValueError("Positive units/scales required; every 2*scale must fit memory.")
        self.base_activation = base_activation
        self.phi = activation(base_activation)
        self.alpha_min = .05
        self.activity_floor = .01

    def build(self, input_shape):
        if input_shape[-2:] != (self.units, self.memory):
            raise ValueError("Expected projected history shape (batch, units, memory).")
        h, m, count = self.units, self.memory, len(self.scales)
        self.wavelet_kernels = []
        levels = np.zeros((count, m), np.float32)
        steps = np.zeros((count, m-1), np.float32)
        for j, s in enumerate(self.scales):
            haar = np.tile(np.r_[np.full(s, -1/s), np.full(s, 1/s)], (h, 1))
            self.wavelet_kernels.append(self.add_weight(
                name=f"wavelet_kernel_{j}", shape=(h, 2*s),
                initializer=keras.initializers.Constant(haar), autocast=False))
            levels[j, -2*s:] = 1/(2*s)
            steps[j, -s:] = 1
        # Weight variables (rather than build-scope tensors) work inside tf.function.
        self.level_bank = self.add_weight(name="level_bank", shape=levels.shape,
            initializer=keras.initializers.Constant(levels), trainable=False, autocast=False)
        self.step_bank = self.add_weight(name="step_bank", shape=steps.shape,
            initializer=keras.initializers.Constant(steps), trainable=False, autocast=False)
        probability = (.5-self.alpha_min)/(1-self.alpha_min)
        self.raw_scale_alpha = self.add_weight(name="raw_scale_alpha", shape=(count, h),
            initializer=keras.initializers.Constant(math.log(probability/(1-probability))), autocast=False)
        self.gain_weight = self.add_weight(name="gain_weight", shape=(count, h, 3), initializer="zeros", autocast=False)
        self.gain_bias = self.add_weight(name="gain_bias", shape=(count, h), initializer="zeros", autocast=False)
        self.beta_wavelet = self.add_weight(name="beta_wavelet", shape=(count, h),
            initializer=keras.initializers.Constant(.02), autocast=False)
        mixer = np.zeros(((1+3*count)*h, h), np.float32)
        mixer[:h] = np.eye(h)
        for j in range(count):
            for k, value in enumerate((.05/count, .05/count, 1.)):
                start = (1+3*j+k)*h
                mixer[start:start+h] = np.eye(h)*value
        self.mix_kernel = self.add_weight(name="mix_kernel", shape=mixer.shape,
            initializer=keras.initializers.Constant(mixer))
        self.mix_bias = self.add_weight(name="mix_bias", shape=(h,), initializer="zeros")
        super().build(input_shape)

    def scale_orders(self):
        return self.alpha_min+(1-self.alpha_min)*tf.sigmoid(tf.cast(self.raw_scale_alpha, tf.float32))

    def prepare_kernels(self):
        """Loop-invariant banks: calculate once per full sequence, with gradients."""
        base, fractional = [], []
        orders = self.scale_orders()
        for j, s in enumerate(self.scales):
            kernel = tf.cast(self.wavelet_kernels[j], tf.float32)
            kernel -= tf.reduce_mean(kernel, -1, keepdims=True)
            base.append(tf.pad(kernel, [[0, 0], [self.memory-2*s, 0]]))
            exponent = orders[j, :, None]
            grid = tf.range(1, s, dtype=tf.float32)[None, :]
            tail = tf.pow(grid+1, exponent)-tf.pow(grid, exponent)
            weights = tf.concat([tf.ones_like(exponent), tail], -1)/tf.pow(float(s), exponent)
            correction = tf.reverse(weights-1./s, [-1])
            fractional.append(tf.pad(tf.concat([-correction, correction], -1),
                                      [[0, 0], [self.memory-2*s, 0]]))
        return tf.stack(base), tf.stack(fractional)

    def apply_prepared(self, history_a, history_z, banks, parameters=None):
        dtype = history_a.dtype
        # Sensitive fractional powers, activity statistics and controller stay float32.
        a = tf.cast(history_a, tf.float32)
        z = tf.cast(history_z, tf.float32)
        base, fractional = banks
        if parameters is None:
            parameters = tuple(tf.cast(v,tf.float32) for v in (
                self.level_bank,self.step_bank,self.gain_bias,self.gain_weight,
                self.beta_wavelet,self.mix_kernel,self.mix_bias))
        level_bank,step_bank,gain_bias,gain_weight,beta_wavelet,mix_kernel,mix_bias = parameters
        detail = tf.einsum("bhm,shm->bsh", a, base)
        filtered_z = tf.einsum("bhm,shm->bsh", z, base)
        levels = tf.einsum("bhm,sm->bsh", a, tf.cast(level_bank, tf.float32))
        # Center at the current value before second moments to reduce cancellation.
        centered = a-a[:, :, -1:]
        mean = tf.einsum("bhm,sm->bsh", centered, tf.cast(level_bank, tf.float32))
        second = tf.einsum("bhm,sm->bsh", tf.square(centered), tf.cast(level_bank, tf.float32))
        activity = tf.sqrt(tf.maximum(second-tf.square(mean), 0.)+self.activity_floor**2)
        differences = a[:, :, 1:]-a[:, :, :-1]
        movement = tf.einsum("bhm,sm->bsh", differences, tf.cast(step_bank, tf.float32))
        travel = tf.einsum("bhm,sm->bsh", tf.abs(differences), tf.cast(step_bank, tf.float32))
        coherence = tf.abs(movement)/(travel+self.activity_floor)
        contrast = tf.abs(detail)/activity
        departure = tf.abs(a[:, None, :, -1]-levels)/activity
        features = tf.stack([contrast/(1+contrast), coherence, departure/(1+departure)], -1)
        gain = tf.tanh(tf.cast(gain_bias, tf.float32)+tf.reduce_sum(
            features*tf.cast(gain_weight, tf.float32), -1))
        detail += gain*tf.einsum("bhm,shm->bsh", a, fractional)
        filtered_z += gain*tf.einsum("bhm,shm->bsh", z, fractional)
        paths = tf.stack([self.phi(levels), self.phi(detail),
            tf.cast(beta_wavelet, tf.float32)*(self.phi(detail)-filtered_z)], axis=2)
        paths = tf.reshape(paths, [tf.shape(a)[0], 3*len(self.scales)*self.units])
        features_out = tf.concat([z[:, :, -1], paths], -1)
        result = tf.matmul(tf.cast(features_out, dtype), tf.cast(mix_kernel, dtype))
        return result+tf.cast(mix_bias, dtype)

    def _filter(self, values, banks):
        # Banks: (filters,channels,memory), oldest first. Depthwise convolution
        # applies independent temporal kernels to each channel, in parallel.
        shape = tf.shape(values)
        prefix = tf.broadcast_to(values[:, :1, :], [shape[0], self.memory-1, self.units])
        padded = tf.concat([prefix, values], axis=1)[:, None, :, :]
        kernel = tf.transpose(banks, [2, 1, 0])[None, :, :, :]
        filtered = tf.nn.depthwise_conv2d(padded, kernel, strides=[1, 1, 1, 1], padding="VALID")
        filtered = tf.reshape(filtered, [shape[0], shape[1], self.units, tf.shape(banks)[0]])
        return tf.transpose(filtered, [0, 1, 3, 2])

    def apply_sequence(self, inputs):
        n = self
        a = tf.cast(inputs, tf.float32)
        z = self.phi(a)
        base, fractional = n.prepare_kernels()
        all_filters = tf.concat([base, fractional], axis=0)
        all_paths = self._filter(tf.concat([a, z], axis=0), all_filters)
        paths_a, paths_z = tf.split(all_paths, 2, axis=0)
        base_a, delta_a = tf.split(paths_a, 2, axis=2)
        base_z, delta_z = tf.split(paths_z, 2, axis=2)
        level_bank = tf.broadcast_to(tf.cast(n.level_bank, tf.float32)[:, None, :],
                                    [len(self.scales), self.units, self.memory])
        # Anchor moments at the initial value to reduce cancellation. These
        # centered second moments equal the trailing-window population variance.
        centered = a-a[:, :1, :]
        moments = self._filter(tf.concat([centered, tf.square(centered)], axis=0), level_bank)
        mean, second = tf.split(moments, 2, axis=0)
        levels = mean+a[:, :1, None, :]
        activity = tf.sqrt(tf.maximum(second-tf.square(mean), 0.)+n.activity_floor**2)
        increments = tf.concat([tf.zeros_like(a[:, :1]), a[:, 1:]-a[:, :-1]], axis=1)
        step_bank = tf.pad(tf.cast(n.step_bank, tf.float32), [[0, 0], [1, 0]])
        step_bank = tf.broadcast_to(step_bank[:, None, :],
                                   [len(self.scales), self.units, self.memory])
        motion = self._filter(tf.concat([increments, tf.abs(increments)], axis=0), step_bank)
        movement, travel = tf.split(motion, 2, axis=0)
        coherence = tf.abs(movement)/(travel+n.activity_floor)
        contrast = tf.abs(base_a)/activity
        departure = tf.abs(a[:, :, None, :]-levels)/activity
        features = tf.stack([contrast/(1.+contrast), coherence, departure/(1.+departure)], -1)
        gain = tf.tanh(tf.cast(n.gain_bias, tf.float32)+tf.reduce_sum(
            tf.cast(n.gain_weight, tf.float32)*features, axis=-1))
        details = base_a+gain*delta_a
        filtered_z = base_z+gain*delta_z
        features_out = tf.stack([self.phi(levels), self.phi(details),
            tf.cast(n.beta_wavelet, tf.float32)*(self.phi(details)-filtered_z)], axis=3)
        features_out = tf.reshape(features_out, [tf.shape(a)[0], tf.shape(a)[1],
                                               3*len(self.scales)*self.units])
        features_out = tf.concat([z, features_out], axis=-1)
        result = tf.matmul(tf.cast(features_out, inputs.dtype), tf.cast(n.mix_kernel, inputs.dtype))
        return result+tf.cast(n.mix_bias, inputs.dtype)

    def call(self, inputs):
        return self.apply_prepared(inputs, self.phi(inputs), self.prepare_kernels())

    def get_config(self):
        return {**super().get_config(), "units": self.units, "memory": self.memory, "scales": list(self.scales), "base_activation":self.base_activation}


"""Graph-native Keras LSTM with a gated fractional-wavelet candidate neuron."""
import tensorflow as tf
from tensorflow import keras


@register
class GatedFractionalWaveletLSTM(keras.layers.Layer):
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
        self.neuron = GatedFractionalWaveletNeuron(units, memory, scales, base_activation=candidate_activation, dtype=self.dtype_policy)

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
        history_z = tf.zeros_like(history)
        seen = tf.zeros([batch], tf.bool)
        # Full-window projection and fractional powers are outside the recurrent loop.
        projected = tf.matmul(inputs, self.kernel)+self.bias
        banks = self.neuron.prepare_kernels()
        outputs = tf.TensorArray(inputs.dtype, size=timesteps if self.return_sequences else 0)
        def step(t, h, c, history, history_z, seen, outputs):
            gates = projected[:, t]+tf.matmul(h, self.recurrent_kernel)
            i, f, a, o = tf.split(gates, 4, -1)
            z = self.phi(a)
            new_history = tf.where(seen[:, None, None],
                tf.concat([history[:, :, 1:], a[:, :, None]], -1),
                a[:, :, None]+tf.zeros_like(history))
            new_z = tf.where(seen[:, None, None],
                tf.concat([history_z[:, :, 1:], z[:, :, None]], -1),
                z[:, :, None]+tf.zeros_like(history_z))
            g = self.neuron.apply_prepared(new_history, new_z, banks)
            new_c = self.gate_phi(f)*c+self.gate_phi(i)*g
            new_h = self.gate_phi(o)*self.state_phi(new_c)
            valid = tf.ones([batch], tf.bool) if mask is None else tf.cast(mask[:, t], tf.bool)
            h = tf.where(valid[:, None], new_h, h)
            c = tf.where(valid[:, None], new_c, c)
            history = tf.where(valid[:, None, None], new_history, history)
            history_z = tf.where(valid[:, None, None], new_z, history_z)
            seen = tf.logical_or(seen, valid)
            if self.return_sequences:
                outputs = outputs.write(t, h)
            return t+1, h, c, history, history_z, seen, outputs
        _, h, c, _, _, _, outputs = tf.while_loop(
            lambda t, *_: t < timesteps, step,
            (0, h, c, history, history_z, seen, outputs), parallel_iterations=1,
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
        base, fractional = self.neuron.prepare_kernels()
        recurrent = tf.convert_to_tensor(self.recurrent_kernel)
        parameters = tuple(tf.cast(v,tf.float32) for v in (
            self.neuron.level_bank,self.neuron.step_bank,self.neuron.gain_bias,
            self.neuron.gain_weight,self.neuron.beta_wavelet,self.neuron.mix_kernel,self.neuron.mix_bias))

        def chunk(packed, p, active, recurrent, base, fractional, *parameters):
            h,c,flat,seen = tf.split(packed,[width,width,width*memory,1],axis=-1)
            history = tf.reshape(flat,[batch,width,memory])
            values = tf.TensorArray(inputs.dtype,size=size)
            def inner(t,h,c,history,seen,values):
                i,f,a,o = tf.split(p[:,t]+tf.matmul(h,recurrent),4,-1)
                candidate_history = tf.where(seen[:,:,None]>0,
                    tf.concat([history[:,:,1:],a[:,:,None]],-1),
                    a[:,:,None]+tf.zeros_like(history))
                g = self.neuron.apply_prepared(candidate_history,self.phi(candidate_history),(base,fractional),parameters)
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
            state,values = recompute(state,projected[:,t],valid[:,t],recurrent,base,fractional,*parameters)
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
