from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import tensorflow as tf
import attention_rnn


class ModelBase(object):
    def __init__(self, is_training, config):
        self.config = config
        self.is_training = is_training
        self.batch_size = batch_size = config.batch_size
        self.seq_length = seq_length = config.seq_length
        self.size = size = config.hidden_size
        self.vocab_size = vocab_size = config.vocab_size

        self._input_data = input_data = tf.placeholder(tf.int32, [batch_size, seq_length], name="inputs")
        self._targets = targets = tf.placeholder(tf.int32, [batch_size, seq_length], name="targets")
        self._actual_lengths = tf.placeholder(tf.int32, [batch_size], name="actual_lengths")

        cell = self.create_cell()

        self._initial_state = cell.zero_state(batch_size, tf.float32)

        self._embedding = embedding = tf.get_variable("embedding", [vocab_size, size],
                                                      trainable=config.embedding_trainable)
        inputs = tf.gather(embedding, input_data)

        if is_training and config.keep_prob < 1:
            inputs = tf.nn.dropout(inputs, config.keep_prob)

        output, state = self.rnn(cell, inputs)

        output = tf.reshape(output, [-1, size])
        softmax_w = tf.get_variable("softmax_w", [size, vocab_size])
        softmax_b = tf.get_variable("softmax_b", [vocab_size])
        self._logits = tf.matmul(output, softmax_w) + softmax_b
        self._predict = tf.nn.softmax(self._logits)

        labels = tf.reshape(targets, [batch_size * seq_length, 1])

        self._loss = tf.nn.sampled_softmax_loss(
            tf.transpose(softmax_w), softmax_b, output, labels, config.num_samples, vocab_size)

        self._cost = cost = tf.reduce_sum(self._loss) / batch_size
        self._final_state = state

        if not is_training:
            return

        tvars = tf.trainable_variables()
        grads, _ = tf.clip_by_global_norm(tf.gradients(cost, tvars),
                                          config.max_grad_norm)

        self._lr = tf.Variable(0.0, trainable=False)
        self._optimizer = tf.train.GradientDescentOptimizer(self.lr)
        self._train_op = self._optimizer.apply_gradients(zip(grads, tvars))

    def assign_lr(self, session, lr_value):
        session.run(tf.assign(self.lr, lr_value))

    def create_cell(self):
        raise NotImplementedError

    def rnn(self, cell, inputs):
        raise NotImplementedError

    @property
    def lr(self):
        return self._lr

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

    @property
    def is_attention_model(self):
        raise NotImplementedError

    @property
    def embedding_variable(self):
        return self._embedding


class BasicModel(ModelBase):
    def __init__(self, is_training, config):
        super(BasicModel, self).__init__(is_training, config)

    def create_cell(self, size=None):
        size = size or self.config.hidden_size

        if self.is_training and self.config.keep_prob < 1:
            lstm = tf.nn.rnn_cell.MultiRNNCell([tf.nn.rnn_cell.DropoutWrapper(
                tf.nn.rnn_cell.BasicLSTMCell(size, forget_bias=1.0, state_is_tuple=True),
                output_keep_prob=self.config.keep_prob)] * self.config.num_layers, state_is_tuple=True)

        else:
            lstm = tf.nn.rnn_cell.MultiRNNCell(
                [tf.nn.rnn_cell.BasicLSTMCell(size, forget_bias=1.0, state_is_tuple=True)]
                * self.config.num_layers, state_is_tuple=True)

        return lstm

    def rnn(self, cell, inputs):
        return tf.nn.dynamic_rnn(cell, inputs, sequence_length=self.actual_lengths,
                                 initial_state=self._initial_state)

    @property
    def is_attention_model(self):
        return False


class AttentionModel(BasicModel):
    def __init__(self, is_training, config):
        self._num_attns = len(config.attention)
        self._num_tasks = len(config.attention) + 1
        self._masks = tf.placeholder(tf.bool,
                                     [config.batch_size, config.seq_length, len(config.attention)], name="masks")
        self._max_attention = config.max_attention
        self._lambda_type = config.lambda_type
        self._min_tensor = tf.ones([config.batch_size, self._max_attention]) * -1e-38

        super(AttentionModel, self).__init__(is_training, config)

    @property
    def masks(self):
        return self._masks

    @property
    def num_tasks(self):
        return self._num_tasks

    def create_cell(self, size=None):
        cell = super(AttentionModel, self).create_cell()
        cell = attention_rnn.AttentionCell(cell, self._max_attention, self.size, self._num_attns,
                                           self._lambda_type, self._min_tensor)
        return cell

    def rnn(self, cell, inputs):
        inputs = tf.concat(2, [inputs, tf.cast(self._masks, tf.float32)])
        return tf.nn.dynamic_rnn(cell, inputs, sequence_length=self.actual_lengths,
                                 initial_state=self._initial_state)

    @property
    def is_attention_model(self):
        return True


class AttentionOverOutputModel(AttentionModel):
    """
    Language model output is double the size, with half the output being considered the language model
    and half considered the input to the attention mechanism
    """
    def __init__(self, is_training, config):
        super(AttentionOverOutputModel, self).__init__(is_training, config)

    def create_cell(self, size=None):
        lstm = BasicModel.create_cell(self, size=self.size * 2)
        cell = attention_rnn.AttentionOverOutputCell(lstm, self._max_attention, self.size,
                                                     self._num_attns, self._lambda_type, self._min_tensor)
        return cell

    def rnn(self, cell, inputs):
        output, state = super(AttentionOverOutputModel, self).rnn(cell, inputs)
        output = tf.slice(output, [0, 0, 0], [-1, -1, self.size])
        return output, state


class AttentionKeyValueModel(AttentionModel):
    """
    Language model output is triple the size, with the first 3rd of the output being considered the language model
    the second 3rd, the state that drives the attention mechanism
    and the last 3rd the vector representations attended over
    """

    def __init__(self, is_training, config):
        super(AttentionKeyValueModel, self).__init__(is_training, config)

    def create_cell(self, size=None):
        lstm = BasicModel.create_cell(self, size=self.size * 3)
        cell = attention_rnn.AttentionKeyValueCell(lstm, self._max_attention, self.size,
                                                   self._num_attns, self._lambda_type, self._min_tensor)
        return cell

    def rnn(self, cell, inputs):
        output, state = super(AttentionKeyValueModel, self).rnn(cell, inputs)
        output = tf.slice(output, [0, 0, 0], [-1, -1, self.size])
        return output, state


class AttentionWithoutLambdaModel(AttentionKeyValueModel):
    def __init__(self, is_training, config):
        super(AttentionWithoutLambdaModel, self).__init__(is_training, config)

    def create_cell(self, size=None):
        lstm = BasicModel.create_cell(self, size=self.size * 3)
        cell = attention_rnn.AttentionWithoutLambdaCell(lstm, self._max_attention, self.size,
                                                        self._num_attns, self._lambda_type, self._min_tensor)
        return cell