from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import pyreader
import tensorflow as tf
import numpy as np

from tensorflow.models.rnn import rnn_cell
from tensorflow.models.rnn import seq2seq

from BeamSearchTree import BeamSearchTreeNode
from naga.shared.trainer import Trainer
from tfrnn.batcher import SimpleBatcher
from tfrnn.hooks import SpeedHook, PerplexityHook
from tfrnn.rnn import Encoder
from tfrnn.util import save_model
from tfrnn.util import load_model

flags = tf.flags

flags.DEFINE_string("data_path", "/Users/avishkar/pythonRepos/debug", "data_path")

FLAGS = flags.FLAGS

####################################
########     CONFIG      ###########
####################################


class ModelConfig(object):
    init_scale = 0.1
    max_grad_norm = 5
    num_layers = 2
    input_seq_length = 2
    output_seq_length = 2
    hidden_size = 200
    input_size = 200
    max_epoch = 10
    keep_prob = 1.0
    batch_size = 1
    debug = True
    beam_width = 2

####################################


class PyModel(object):

    def __init__(self, is_training, config):
        self.batch_size = batch_size = config.batch_size
        self.input_seq_length = input_seq_length = config.input_seq_length
        self.output_seq_length = output_seq_length = config.output_seq_length
        size = config.hidden_size
        vocab_size = config.vocab_size

        self._input_data = tf.placeholder(tf.int32, [batch_size, input_seq_length], name="inputs")
        self._targets = tf.placeholder(tf.int32, [batch_size, output_seq_length], name="targets")

        def cell_factory(h):
            if is_training and config.keep_prob < 1:
                return rnn_cell.MultiRNNCell([rnn_cell.BasicLSTMCell(h, forget_bias=1.0)] * config.num_layers)

            return rnn_cell.MultiRNNCell([rnn_cell.DropoutWrapper(rnn_cell.BasicLSTMCell(h, forget_bias=1.0), output_keep_prob=config.keep_prob)] * config.num_layers) \

        lstm = Encoder(cell_factory, config.input_size, config.hidden_size)

        self._initial_state = lstm.cell.zero_state(batch_size, tf.float32)

        with tf.device("/cpu:0"):
            embedding = tf.get_variable("embedding", [vocab_size, size])
            inputs = tf.nn.embedding_lookup(embedding, self._input_data)

        if is_training and config.keep_prob < 1:
            inputs = tf.nn.dropout(inputs, config.keep_prob)

        inputs = [tf.squeeze(input_, [1]) for input_ in tf.split(1, input_seq_length, inputs)]
        outputs, state = lstm(inputs, self._initial_state)

        output = tf.reshape(tf.concat(1, outputs), [-1, size])
        softmax_w = tf.get_variable("softmax_w", [size, vocab_size])
        softmax_b = tf.get_variable("softmax_b", [vocab_size])
        self._logits = tf.matmul(output, softmax_w) + softmax_b
        self._predict = tf.nn.softmax(self._logits)

        self._loss = seq2seq.sequence_loss_by_example([self._logits],
                                                [tf.reshape(self._targets, [-1])],
                                                [tf.ones([batch_size * output_seq_length])],
                                                vocab_size)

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


def train(data_path):
    config = ModelConfig()

    eval_config = ModelConfig()
    eval_config.batch_size = 1

    train_data, valid_data, test_data, vocab_size, _ = \
        pyreader.get_data(data_path, config.input_seq_length)

    print("Vocab size: %d" % vocab_size)

    config.vocab_size = vocab_size
    eval_config.vocab_size = vocab_size

    train_batcher = SimpleBatcher(train_data, config.batch_size, description="train")
    valid_batcher = SimpleBatcher(valid_data, config.batch_size, description="valid")
    #test_batcher = SimpleBatcher(test_data, eval_config.batch_size, description="test")

    with tf.Graph().as_default(), tf.Session() as session:
        initializer = tf.random_uniform_initializer(-config.init_scale,
                                                    config.init_scale)
        with tf.variable_scope("model", reuse=None, initializer=initializer):
            m = PyModel(is_training=True, config=config)
        with tf.variable_scope("model", reuse=True, initializer=initializer):
            mvalid = PyModel(is_training=False, config=config)
            mtest = PyModel(is_training=False, config=eval_config)

        summary_writer = tf.train.SummaryWriter("./out/save", graph_def=session.graph_def)
        hooks = [
            SpeedHook(summary_writer, 100, config.batch_size),
            # LossHook(summary_writer, 100),
            PerplexityHook(summary_writer, train_batcher, [m.input_data], config.batch_size, config.vocab_size, config.output_seq_length, m.logits, m.initial_state, m.final_state),
            PerplexityHook(summary_writer, valid_batcher, [mvalid.input_data], config.batch_size, config.vocab_size, config.output_seq_length, mvalid.logits, mvalid.initial_state, mvalid.final_state)
        ]

        placeholders = [m.input_data, m.targets]
        trainer = Trainer(m.optimizer, config.max_epoch, hooks, m.initial_state, m.final_state, m.train_op)
        trainer(train_batcher, placeholders=placeholders, loss=m.loss, model=m.logits, session=session)

        saver = tf.train.Saver(tf.trainable_variables())
        print("Saving model...")
        save_model(saver, session, './out/model/', m.predict, None)


def best_k(np_array, k):
    indices = np.argpartition(np_array, -k)[-k:]
    return indices[np.argsort(np_array[indices])]


def test(data_path):

    config = ModelConfig()
    config.batch_size = 1
    config.input_seq_length = 1
    config.output_seq_length = 1

    data, _, _, vocab_size, word_to_id = pyreader.get_data(data_path, config.input_seq_length)
    inv_map = {v: k for k, v in word_to_id.items()}

    config.vocab_size = vocab_size
    # batcher = SimpleBatcher(data, config.batch_size, description="train")

    with tf.Graph().as_default(), tf.Session() as session:
        initializer = tf.random_uniform_initializer(-config.init_scale,
                                                    config.init_scale)

        with tf.variable_scope("model", reuse=None, initializer=initializer):
            model = PyModel(is_training=False, config=config)

        init = tf.initialize_all_variables()
        session.run(init)

        state = session.run(model.initial_state)

        load_model(session,  './out/model/latest/')

        # Perplexity will only work when input_seq_length = output_seq_length
        # summary_writer = tf.train.SummaryWriter("./out/save", graph_def=session.graph_def)
        # perplexity = PerplexityHook(summary_writer, batcher, [model.input_data], config.batch_size, config.vocab_size,
        #                            config.output_seq_length, model.logits, model.initial_state, model.final_state)

        # perplexity(session, 1, 0, model, None)

        output = ['class']
        # for i in range(0, 100):
        # tokens_to_predict = 3
        # output.append(inv_map[np.argmax(probabilities, axis=1)[0]])

        tokens_to_predict = 3

        tree = BeamSearchTreeNode(word_to_id[output[-1]], state, 1)
        tree = beam_search(session, model, tree, config.beam_width, tokens_to_predict)
        path = find_path(tree)
        tokens = [inv_map[token_id] for token_id in path]

        output.extend(tokens)

        print(" ".join(tokens))


def find_path(tree):

    paths = []

    def search_tree(path, node, path_prob):
        if not node.children:
            paths.append((path, path_prob))
        else:
            for child in node.children:
                search_tree(path + [child.token_id], child, path_prob + np.log(child.probability))

    search_tree([], tree, 0)
    max_path = max(paths, key=lambda x: x[1])[0]

    return max_path


def beam_search(session, model, root, beam_width, depth):

    def beam(tree_node):
        feed_dict = {
            model.input_data: np.array([np.array([tree_node.token_id])]),
            model.initial_state: tree_node.state
        }

        probabilities, state = session.run([model.predict, model.final_state], feed_dict)
        best_k_indices = best_k(probabilities[0], beam_width)
        for token_idx in best_k_indices:
            probability = probabilities[0][token_idx]
            tree_node.add_child(BeamSearchTreeNode(token_idx, state, probability))

    def beam_search_recursive(tree, current_depth):
        if current_depth < depth:
            for child in tree.children:
                beam(child)
                beam_search_recursive(child, current_depth+1)

    beam(root)
    beam_search_recursive(root, 1)
    return root


if __name__ == "__main__":
    train(FLAGS.data_path)
    test(FLAGS.data_path)




