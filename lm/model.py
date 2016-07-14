from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import tensorflow as tf
from tensorflow.python.ops import rnn_cell

import attention_rnn
import tfutils


class ModelBase(object):
    def __init__(self, is_training, config):
        self.config = config
        self.is_training = is_training
        self.batch_size = batch_size = config.batch_size
        self.input_seq_length = input_seq_length = config.input_seq_length
        self.output_seq_length = output_seq_length = config.output_seq_length
        self.size = size = config.hidden_size
        self.vocab_size = vocab_size = config.vocab_size

        self._input_data = input_data = tf.placeholder(tf.int64, [batch_size, input_seq_length], name="inputs")
        self._targets = targets = tf.placeholder(tf.int64, [batch_size, output_seq_length], name="targets")
        self._actual_lengths = tf.placeholder(tf.int64, [batch_size], name="actual_lengths")

        cell = self.create_cell()

        self._initial_state = cell.zero_state(batch_size, tf.float32)

        embedding = tf.get_variable("embedding", [vocab_size, size])
        inputs = tf.gather(embedding, input_data)

        if is_training and config.keep_prob < 1:
            inputs = tf.nn.dropout(inputs, config.keep_prob)

        # Note, using time-major format (input is time * batch * embed  rather than batch * time * embed)
        # is slightly more efficient
        output, state = self.rnn(cell, inputs)

        output = tf.reshape(output, [-1, size])
        softmax_w = tf.get_variable("softmax_w", [size, vocab_size])
        softmax_b = tf.get_variable("softmax_b", [vocab_size])
        self._logits = tf.matmul(output, softmax_w) + softmax_b
        self._predict = tf.nn.softmax(self._logits)

        labels = tf.reshape(targets, [batch_size * output_seq_length, 1])

        self._loss = tf.nn.sampled_softmax_loss(
            tf.transpose(softmax_w), softmax_b, output, labels, config.num_samples, vocab_size)

        self._cost = cost = tf.reduce_sum(self._loss) / batch_size
        self._final_state = state

        if not is_training:
            return

        tvars = tf.trainable_variables()
        grads, _ = tf.clip_by_global_norm(tf.gradients(cost, tvars),
                                          config.max_grad_norm)

        self._optimizer = tf.train.AdamOptimizer()
        self._train_op = self._optimizer.apply_gradients(zip(grads, tvars))

    def create_cell(self):
        raise NotImplementedError

    def rnn(self, cell, inputs):
        raise NotImplementedError

    @property
    def input_data(self):
        return self._input_data

    @property
    def targets(self):
        return self._targets

    @property
    def initial_state(self):
        return self._initial_state

    @property
    def cost(self):
        return self._cost

    @property
    def final_state(self):
        return self._final_state

    @property
    def train_op(self):
        return self._train_op

    @property
    def optimizer(self):
        return self._optimizer

    @property
    def logits(self):
        return self._logits

    @property
    def predict(self):
        return self._predict

    @property
    def loss(self):
        return self._loss

    @property
    def actual_lengths(self):
        return self._actual_lengths


class BasicModel(ModelBase):
    def __init__(self, is_training, config):
        super(BasicModel, self).__init__(is_training, config)

    def create_cell(self):
        if self.is_training and self.config.keep_prob < 1:
            lstm = tf.nn.rnn_cell.MultiRNNCell([tf.nn.rnn_cell.DropoutWrapper(
                tf.nn.rnn_cell.BasicLSTMCell(self.config.hidden_size, forget_bias=1.0, state_is_tuple=True),
                output_keep_prob=self.config.keep_prob)] * self.config.num_layers, state_is_tuple=True)

        else:
            lstm = tf.nn.rnn_cell.MultiRNNCell(
                [tf.nn.rnn_cell.BasicLSTMCell(self.config.hidden_size, forget_bias=1.0, state_is_tuple=True)]
                * self.config.num_layers, state_is_tuple=True)

        return lstm

    def rnn(self, cell, inputs):
        return tf.nn.dynamic_rnn(cell, inputs, sequence_length=self.actual_lengths,
                                 initial_state=self._initial_state)


class AttentionModel2(BasicModel):
    def __init__(self, is_training, config):
        super(AttentionModel2, self).__init__(is_training, config)

    def rnn(self, cell, inputs):
        return attention_rnn.rnn(cell, inputs, self.initial_state, self.actual_lengths)


class AttentionModel(BasicModel):
    def __init__(self, is_training, config):
        self._is_var = tf.placeholder(tf.bool, [config.batch_size, config.input_seq_length], name="is_var")
        self.max_attention = config.max_attention
        self._attention_var_input = tf.placeholder(tf.float32,
                                                  [config.batch_size, self.max_attention, config.hidden_size],
                                                  name="attention_var_input")
        self._attention_var_indices = tf.placeholder(tf.int32, [config.batch_size], name="attention_var_indices")

        self.num_tasks = 2

        self.compare = tf.tile(tf.constant([self.max_attention]), [2])
        self.max_indices = tf.tile(tf.constant([self.max_attention - 1]), [config.batch_size])

        super(AttentionModel, self).__init__(is_training, config)

    @property
    def var_mask(self):
        return self._is_var

    @property
    def attention_var_input(self):
        return self._attention_var_input

    @property
    def attention_var_indices(self):
        return self._attention_var_indices

    @property
    def attention_var_input_init(self):
        return tf.zeros([self.batch_size, self.max_attention, self.size])

    @property
    def attention_var_indices_init(self):
        return tf.zeros([self.batch_size])

    @property
    def final_attention_var_input(self):
        return self._final_attention_var_input

    @property
    def final_attention_var_indices(self):
        return self._final_attention_var_indices

    def add_to_attention_input(self, att_input, step_input, step_mask, indices):
        shifted = tf.transpose(tfutils.shift_tensor(tf.transpose(att_input, [1, 0, 2])), [1, 0, 2])
        predicate = tf.logical_and(indices >= self.compare, step_mask)
        new_att_input = tf.select(predicate, shifted, att_input)
        indices = tf.select(predicate, self.max_indices, indices)
        unpacked = tf.unpack(new_att_input)
        for i in range(self.batch_size):
            unpacked[i] = tf.cond(step_mask[i],
                                  lambda: tfutils.replace_matrix_row(
                                      unpacked[i], indices[i], step_input[i, :], self.max_attention, self.size),
                                  lambda: unpacked[i])

        new_att_input = tf.pack(unpacked)
        indices = tf.select(step_mask, indices + 1, indices)
        return new_att_input, indices

    def _rnn_loop(self, step, time_tensor, sequence_length, zero_output, state, cell, state_size,
                  inputs, var_mask, att_var_input, att_var_index):
        state_list = list(tfutils.unpacked_state(state))
        state_shape = [s.get_shape() for s in state_list]
        copy_cond = (time_tensor >= sequence_length)

        def _copy_some_through(new_output, new_state):
            return ([tf.select(copy_cond, zero_output, new_output)] +
                    [tf.select(copy_cond, old_s, new_s)
                     for (old_s, new_s) in zip(state_list, new_state)])

        step_input = inputs[:, step, :]
        new_output, new_state = cell(step_input, state)
        new_state = (list(tfutils.unpacked_state(new_state)))
        lm_output_and_state = _copy_some_through(new_output, new_state)
        (lm_output, final_state) = (
            lm_output_and_state[0], lm_output_and_state[1:])

        lm_output.set_shape(zero_output.get_shape())
        for final_state_i, state_shape_i in zip(final_state, state_shape):
            final_state_i.set_shape(state_shape_i)

        # Attention Network
        def attention_network(att_input, att_index, mask, var_prefix):
            tf.get_variable_scope().reuse_variables()
            step_mask = mask[:, step]
            # add_to_att_predicate = tf.equal(tf.reduce_max(tf.abs(step_mask)), tf.constant(0.0))
            # att_input, att_index = tf.cond(add_to_att_predicate,
            #                               lambda: (att_input, att_index),
            #                               lambda: self.add_to_attention_input(att_input, step_input, step_mask,
            #                                                                   att_index)
            #                               )
            att_input, att_index = self.add_to_attention_input(att_input, step_input, step_mask, att_index)

            shaped_att_input = tf.reshape(att_input, [-1, self.size])
            m1 = tf.matmul(shaped_att_input, tf.get_variable(var_prefix + "w_v"))
            tiled_state = tf.tile(tf.expand_dims(final_state_i, 1), [1, self.max_attention, 1])
            shaped_state = tf.reshape(tiled_state, [-1, self.size])
            m2 = tf.matmul(shaped_state, tf.get_variable(var_prefix + "w_h"))
            m = tf.tanh(m1 + m2)
            alpha = tf.nn.softmax(tf.matmul(m, tf.reshape(tf.get_variable(var_prefix + "w"), [-1, 1])))
            alpha = tf.reshape(alpha, [self.batch_size, 1, self.max_attention])
            attention = tf.batch_matmul(alpha, att_input)
            attention = tf.squeeze(attention)
            return attention, att_input, att_index

        def attention_weighted_output():
            var_attention, new_att_var_input, new_att_var_index = \
                attention_network(att_var_input, att_var_index, var_mask, "att_var_")

            # Combine language model output with attention mechanisms
            lmda = tf.nn.softmax(tf.matmul(final_state_i, tf.get_variable("task_softmax_w")) +
                                 tf.tile(
                                     tf.expand_dims(tf.get_variable("task_softmax_b"), 0),
                                     [self.batch_size, 1]))

            lmda = tf.expand_dims(lmda, 2)

            task_outputs = tf.transpose(tf.pack([lm_output, var_attention]), [1, 2, 0])
            final = tf.squeeze(tf.batch_matmul(task_outputs, lmda))
            return final, new_att_var_input, new_att_var_index

        att_output, new_var_input, new_var_index = attention_weighted_output()
        final_output = tf.select(copy_cond, lm_output, att_output)

        return (
            final_output,
            tfutils.packed_state(structure=state_size, state=final_state),
            new_var_input,
            new_var_index
        )

    def rnn(self, cell, inputs):
        state = self.initial_state
        outputs = []

        with tf.variable_scope("RNN"):
            # Define RNN variables
            tf.get_variable("att_var_w_v", [self.size, self.size])
            tf.get_variable("att_var_w_h", [self.size, self.size])
            tf.get_variable("att_var_w", [self.size])
            tf.get_variable("task_softmax_w", [self.size, self.num_tasks])
            tf.get_variable("task_softmax_b", [self.num_tasks])

            # Unravel the network for seq_length steps
            zero_output = tf.zeros(
                tf.pack([self.batch_size, cell.output_size]), inputs.dtype)

            time = tf.constant(0, dtype=tf.int64, name="time")
            attention_var_input = self._attention_var_input
            attention_var_indices = self._attention_var_indices

            for step in range(self.input_seq_length):
                if step > 0:
                    tf.get_variable_scope().reuse_variables()

                (cell_output, state, attention_var_input, attention_var_indices) = self._rnn_loop(
                    step=step,
                    time_tensor=time + step,
                    sequence_length=self.actual_lengths,
                    zero_output=zero_output,
                    state=state,
                    cell=cell,
                    state_size=cell.state_size,
                    inputs=inputs,
                    var_mask=self.var_mask,
                    att_var_input=attention_var_input,
                    att_var_index=attention_var_indices
                )
                outputs.append(cell_output)

        output = tf.pack(outputs)
        output = tf.transpose(output, [1, 0, 2])
        self._final_attention_var_input = attention_var_input
        self._final_attention_var_indices = attention_var_indices

        return output, state


'''
for step in range(self.input_seq_length):
                if step > 0:
                    tf.get_variable_scope().reuse_variables()
                (cell_output, state) = cell(inputs[:, step, :], state)
                outputs.append(cell_output)
'''
