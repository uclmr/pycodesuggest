import tensorflow as tf


class AttentionCell(tf.nn.rnn_cell.RNNCell):
    def __init__(self, cell, attn_length, size, num_tasks):
        if not isinstance(cell, tf.nn.rnn_cell.RNNCell):
            raise TypeError('The parameter cell is not RNNCell.')
        if attn_length <= 0:
            raise ValueError('attn_length should be greater than zero, got %s'
                             % str(attn_length))

        self._cell = cell
        self._attn_length = attn_length
        self._size = size
        self._num_tasks = num_tasks

    @property
    def state_size(self):
        size = (self._cell.state_size,
                self._size * self._attn_length)
        return size

    @property
    def output_size(self):
        return self._cell.output_size

    def __call__(self, inputs, state, scope=None):
        '''
        Assuming that inputs is a concatenation of the embedding (batch x size)
        and the mask (batch x 1)
        :param inputs: Concatenation of input embedding and boolean mask (batch x (size+1))
        :param state:
        :param scope:
        :return:
        '''
        with tf.variable_scope(scope or type(self).__name__):
            state, attn_states = state
            lm_input = inputs[:, 0:self._size]
            mask = tf.squeeze(tf.cast(inputs[:, self._size:self._size+1], tf.bool), [1])
            attn_input = tf.reshape(attn_states, [-1, self._attn_length, self._size])

            lm_output, new_state = self._cell(lm_input, state)
            h = state[-1][-1]  # The last layer's recurrent state
            attn_output = self._attention(h, attn_input)
            lmda = self._lambda(h)

            final_output = self._weighted_output([lm_output, attn_output], lmda)
            new_attn_states = self._attention_states(attn_input, lm_input, mask)
            # Change lm_input above for the different attention methods (eg to a slice of lm_output)

            new_attn_states = tf.reshape(new_attn_states, [-1, self._attn_length * self._size])
            return final_output, (new_state, new_attn_states)

    def _weighted_output(self, outputs, weights):
        packed = tf.pack(outputs)
        packed = tf.transpose(packed, [1, 2, 0])
        weights = tf.expand_dims(weights, 2)
        out = tf.batch_matmul(packed, weights)
        return tf.squeeze(out, [2])

    def _lambda(self, state):
        with tf.variable_scope("Lambda"):
            w_lambda = tf.get_variable("W_lambda", [self._size, self._num_tasks])
            b_lambda = tf.get_variable("b_lambda", [self._num_tasks])
            return tf.nn.softmax(tf.matmul(state, w_lambda) + b_lambda)

    def _attention_states(self, attn_input, lm_input, mask):
        new_attn_input = tf.concat(1, [
            tf.slice(attn_input, [0, 1, 0], [-1, -1, -1]),
            tf.expand_dims(lm_input, 1)
            ])
        new_attn_input = tf.select(mask, new_attn_input, attn_input)
        return new_attn_input

    def _attention(self, state, attn_input):
        with tf.variable_scope('Attention'):
            w = tf.expand_dims(tf.get_variable('w', [self._size]), 1)
            W_input = tf.get_variable("W_input", [self._size, self._size])
            W_state = tf.get_variable("W_state", [self._size, self._size])

            attn_input_shaped = tf.reshape(attn_input, [-1, self._size])
            m1 = tf.matmul(attn_input_shaped, W_input)
            m2 = tf.tile(tf.matmul(state, W_state), [self._attn_length, 1])
            M = tf.tanh(m1 + m2)
            alpha = tf.nn.softmax(tf.matmul(M, w))
            alpha = tf.expand_dims(tf.reshape(alpha, [-1, self._attn_length]), 2)
            attn_vec = tf.reduce_sum(attn_input * alpha, 1)
            return attn_vec
