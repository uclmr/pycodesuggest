from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import tensorflow as tf

from tfrnn.rnn import Encoder


class Model(object):
    def __init__(self, is_training, config):
        self.batch_size = batch_size = config.batch_size
        self.input_seq_length = input_seq_length = config.input_seq_length
        self.output_seq_length = output_seq_length = config.output_seq_length
        size = config.hidden_size
        vocab_size = config.vocab_size

        input_data = self._input_data = tf.placeholder(tf.int64, [batch_size, input_seq_length], name="inputs")
        targets = self._targets = tf.placeholder(tf.int64, [batch_size, output_seq_length], name="targets")

        def cell_factory(h):
            if is_training and config.keep_prob < 1:
                return tf.nn.rnn_cell.MultiRNNCell([tf.nn.rnn_cell.DropoutWrapper(
                    tf.nn.rnn_cell.BasicLSTMCell(h, forget_bias=1.0, state_is_tuple=True),
                    output_keep_prob=config.keep_prob)] * config.num_layers, state_is_tuple=True)

            return tf.nn.rnn_cell.MultiRNNCell(
                [tf.nn.rnn_cell.BasicLSTMCell(h, forget_bias=1.0, state_is_tuple=True)] * config.num_layers,
                state_is_tuple=True)

        lstm = Encoder(cell_factory, config.input_size, config.hidden_size)

        self._initial_state = lstm.cell.zero_state(batch_size, tf.float32)

        # with tf.device("/cpu:0"):
        #    embedding = tf.get_variable("embedding", [vocab_size, size])
        #    inputs = tf.nn.embedding_lookup(embedding, input_data)

        embedding = tf.get_variable("embedding", [vocab_size, size])
        inputs = tf.gather(embedding, input_data)

        if is_training and config.keep_prob < 1:
            inputs = tf.nn.dropout(inputs, config.keep_prob)

        inputs = [tf.squeeze(input_, [1]) for input_ in tf.split(1, input_seq_length, inputs)]
        outputs, state = lstm(inputs, self._initial_state)

        output = tf.reshape(tf.concat(1, outputs), [-1, size])
        softmax_w = tf.get_variable("softmax_w", [size, vocab_size])
        softmax_b = tf.get_variable("softmax_b", [vocab_size])
        self._logits = tf.matmul(output, softmax_w) + softmax_b
        self._predict = tf.nn.softmax(self._logits)

        labels = tf.reshape(targets, [batch_size * output_seq_length, 1])
        # self._loss = tf.nn.sparse_softmax_cross_entropy_with_logits(self._logits, tf.reshape(targets, [-1]))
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

    def assign_lr(self, session, lr_value):
        session.run(tf.assign(self.lr, lr_value))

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
