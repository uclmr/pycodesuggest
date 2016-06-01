from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import pyreader
import tensorflow as tf
import numpy as np
import pickle
import os
import sys

from BeamSearchTree import BeamSearchTreeNode
from naga.shared.trainer import Trainer
from tfrnn.batcher import SimpleBatcher
from tfrnn.hooks import SpeedHook, PerplexityHook

from tfrnn.util import save_model
from tfrnn.util import load_model
from model import Model

flags = tf.flags

flags.DEFINE_string("data_path", "/Users/avishkar/pythonRepos", "data path")
flags.DEFINE_boolean("train", False, "train the model")
flags.DEFINE_boolean("test", False, "test the model")

FLAGS = flags.FLAGS

####################################
########     CONFIG      ###########
####################################


class ModelConfig(object):
    init_scale = 0.1
    max_grad_norm = 5
    num_layers = 2
    input_seq_length = 20
    output_seq_length = 20
    hidden_size = 200
    input_size = 200
    max_epoch = 50
    keep_prob = 0.9
    batch_size = 100
    debug = True
    beam_width = 3

####################################


def train(data_path):
    config = ModelConfig()

    eval_config = ModelConfig()
    eval_config.batch_size = 1

    train_path = os.path.join(data_path, "train_files.txt")
    valid_path = os.path.join(data_path, "valid_files.txt")

    train_data, word_to_id = pyreader.get_data(data_path, train_path, config.input_seq_length)
    valid_data, _ = pyreader.get_data(data_path, valid_path, config.input_seq_length, word_to_id=word_to_id)

    vocab_size = len(word_to_id)
    print("Vocab size: %d" % vocab_size)
    #sys.stdout.flush()

    config.vocab_size = vocab_size
    eval_config.vocab_size = vocab_size

    train_batcher = SimpleBatcher(train_data, config.batch_size, description="train")
    valid_batcher = SimpleBatcher(valid_data, config.batch_size, description="valid")

    with tf.Graph().as_default(), tf.Session() as session:
        initializer = tf.random_uniform_initializer(-config.init_scale,
                                                    config.init_scale)
        with tf.variable_scope("model", reuse=None, initializer=initializer):
            m = Model(is_training=True, config=config)
        with tf.variable_scope("model", reuse=True, initializer=initializer):
            mvalid = Model(is_training=False, config=config)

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
        dict_file = open("./out/word_to_id.model", "wb")
        pickle.dump(word_to_id, dict_file)


def best_k(np_array, k):
    indices = np.argpartition(np_array, -k)[-k:]
    return indices[np.argsort(np_array[indices])]


def test(data_path):

    config = ModelConfig()
    config.batch_size = 1
    config.input_seq_length = 1
    config.output_seq_length = 1

    dict_file = open("./out/word_to_id.model", "rb")
    word_to_id = pickle.load(dict_file)
    test_list_file = os.path.join(data_path, "test_files.txt")
    data, _ = pyreader.get_data(data_path, test_list_file, config.input_seq_length, word_to_id=word_to_id)

    inv_map = {v: k for k, v in word_to_id.items()}

    config.vocab_size = len(word_to_id)
    # batcher = SimpleBatcher(data, config.batch_size, description="train")

    with tf.Graph().as_default(), tf.Session() as session:
        with tf.variable_scope("model"):
            model = Model(is_training=False, config=config)

        state = session.run(model.initial_state)

        load_model(session,  './out/model/latest/')

        # Perplexity will only work when input_seq_length = output_seq_length
        # summary_writer = tf.train.SummaryWriter("./out/save", graph_def=session.graph_def)
        # perplexity = PerplexityHook(summary_writer, batcher, [model.input_data], config.batch_size, config.vocab_size,
        #                            config.output_seq_length, model.logits, model.initial_state, model.final_state)

        # perplexity(session, 1, 0, model, None)

        output = ['class']

        tokens_to_predict = 10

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
    if FLAGS.train:
        train(FLAGS.data_path)

    if FLAGS.test:
        test(FLAGS.data_path)

    if not FLAGS.train and not FLAGS.test:
        print("Neither train nor test has been specified, so not running anything")




