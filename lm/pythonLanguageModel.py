from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import gc
import copy
import pyreader
import tensorflow as tf
import pickle
import os
import sys
import shutil
import tempfile
import datetime

from naga.shared.trainer import Trainer
from tfrnn.batcher import QueueBatcher, SimpleBatcher
from tfrnn.hooks import SpeedHook, PerplexityHook, LossHook, SaveModelHook, GeneratorHook

from tfrnn.util import save_model
from tfrnn.util import load_model
from model import Model
from glob import iglob

flags = tf.flags

flags.DEFINE_string("data_path", "/Users/avishkar/pythonRepos", "data path")
flags.DEFINE_boolean("train", False, "train the model")
flags.DEFINE_boolean("test", False, "test the model")
flags.DEFINE_boolean("preprocess", False, "Proprocess data")
flags.DEFINE_boolean("debug", False, "Use debug config")
flags.DEFINE_integer("seq_length", 25, "Sequence length")
flags.DEFINE_integer("batch_size", 100, "Batch size")
flags.DEFINE_integer("max_partition_size", 1000, "Data partitions")
flags.DEFINE_boolean("copy_temp", False, "Copy data to local temp directory")

FLAGS = flags.FLAGS


####################################
########     CONFIG      ###########
####################################


class ModelConfig(object):
    init_scale = 0.1
    max_grad_norm = 5
    num_layers = 2
    hidden_size = 200
    input_size = 200
    max_epoch = 10
    keep_prob = 0.9
    beam_width = 3
    oov_threshold = 20
    oov_prob = 1
    debug = False
    num_samples = 100
    status_iterations = 100000
    batch_size = 1
    input_seq_length = 1
    output_seq_length = 1


class DebugConfig(object):
    init_scale = 0.1
    max_grad_norm = 5
    num_layers = 2
    hidden_size = 200
    input_size = 200
    max_epoch = 20
    keep_prob = 0.9
    beam_width = 3
    oov_threshold = 1
    oov_prob = 0.5
    debug = True
    num_samples = 10
    status_iterations = 100


####################################
def train(data_path, config):
    testconfig = ModelConfig()
    t0 = datetime.datetime.now()

    with tf.Graph().as_default(), tf.Session() as session:
        word_to_id_path = os.path.join(data_path, "mapping.map")
        with open(word_to_id_path, "rb") as f:
            word_to_id = pickle.load(f)

        inv_map = {v: k for k, v in word_to_id.items()}
        vocab_size = len(word_to_id)
        print("Vocab size: %d" % vocab_size)
        sys.stdout.flush()

        train_files = [y for x in os.walk(data_path) for y in iglob(os.path.join(x[0], 'all_train_data.dat.part*'))]
        print("Found %d partitions for training data" % len(train_files))
        valid_files = [y for x in os.walk(data_path) for y in iglob(os.path.join(x[0], 'all_valid_data.dat.part*'))]
        print("Found %d partitions for validation data" % len(valid_files))

        if config.copy_temp:
            temp_dir = tempfile.mkdtemp()
            print("Copying data files to %s" % temp_dir)
            train_files = copy_temp_files(train_files, temp_dir)
            valid_files = copy_temp_files(valid_files, temp_dir)

        config.vocab_size = vocab_size
        testconfig.vocab_size = vocab_size

        train_batcher = QueueBatcher(train_files, config.batch_size, description="train")
        valid_batcher = QueueBatcher(valid_files, config.batch_size, description="valid")

        initializer = tf.random_uniform_initializer(-config.init_scale,
                                                    config.init_scale)
        with tf.variable_scope("model", reuse=None, initializer=initializer):
            m = Model(is_training=True, config=config)
        with tf.variable_scope("model", reuse=True, initializer=initializer):
            mvalid = Model(is_training=False, config=config)
            mtest = Model(is_training=False, config=testconfig)

        summary_writer = tf.train.SummaryWriter("./out/save", graph=session.graph)
        valid_perplexity = PerplexityHook(summary_writer, valid_batcher, [mvalid.input_data], config.batch_size, config.vocab_size,
                                          config.output_seq_length, mvalid.logits, mvalid.initial_state, mvalid.final_state)
        test_generator = GeneratorHook(mtest.predict, mtest.initial_state, mtest.final_state,
                                       mtest.input_data, word_to_id, inv_map)

        hooks = [
            SpeedHook(summary_writer, config.status_iterations, config.batch_size),
            LossHook(summary_writer, config.status_iterations),
            valid_perplexity,
            SaveModelHook("./out/model/savetemp/", 0, 1),
            test_generator
        ]

        placeholders = [m.input_data, m.targets]

        trainer = Trainer(m.optimizer, config.max_epoch, hooks, m.initial_state, m.final_state, m.train_op,
                          divisor=config.batch_size*config.input_seq_length)
        trainer(train_batcher, placeholders=placeholders, loss=m.loss, model=m.logits, session=session)

        saver = tf.train.Saver(tf.trainable_variables())
        print("Saving model...")
        save_model(saver, session, './out/modeltemp/', m.predict, config)

        if config.copy_temp:
            shutil.rmtree(temp_dir)

        t1 = datetime.datetime.now()
        print("Total time taken to train: %s" % (t1 - t0))


def copy_temp_files(files, temp_dir):
    temp_files = []
    for file in files:
        target_file = os.path.split(file)[1]
        target_file = os.path.join(temp_dir, target_file)
        shutil.copy2(file, target_file)
        temp_files.append(target_file)
    return temp_files

def test(data_path, config):
    model_path = './out/model/latest/'

    config.batch_size = 100
    config.input_seq_length = 10
    config.output_seq_length = 10

    with open(os.path.join(model_path, "mapping.map"), "rb") as dict_file:
        word_to_id = pickle.load(dict_file)

    test_list_file = os.path.join(data_path, "test_files.txt")
    test_raw = pyreader.read_data(data_path, test_list_file)
    data = pyreader.get_data(test_raw, config.input_seq_length, word_to_id)

    inv_map = {v: k for k, v in word_to_id.items()}

    config.vocab_size = len(word_to_id)
    batcher = SimpleBatcher(data, config.batch_size, description="test")

    with tf.Graph().as_default(), tf.Session() as session:
        with tf.variable_scope("model"):
            model = Model(is_training=False, config=config)

        state = session.run(model.initial_state)

        load_model(session, model_path)

        # Perplexity will only work when input_seq_length = output_seq_length
        summary_writer = tf.train.SummaryWriter("./out/save", graph_def=session.graph_def)
        perplexity = PerplexityHook(summary_writer, batcher, [model.input_data], config.batch_size, config.vocab_size,
                                    config.output_seq_length, model.logits, model.initial_state, model.final_state)

        # perplexity(session, 1, 0, model, None)

        tokens_to_predict = 10
        k = 5

        calc_k_accuracy(batcher, model, config, session, k)

        # beamsearch = BeamSearch(model, config.beam_width, tokens_to_predict)
        # paths = beamsearch.beam_search_k(session, word_to_id['class'], state, k)

        # for path in paths:
        #    tokens = [inv_map[token_id] for token_id in path]
        #    print(" ".join(tokens))


def calc_k_accuracy(batcher, model, config, session, k):
    shaped_targets = tf.reshape(model.targets, [config.batch_size * config.input_seq_length])
    top_k_op = tf.nn.in_top_k(model.predict, shaped_targets, k)
    state = session.run(model.initial_state)

    total = 0
    correct = 0

    for values in batcher:
        state, result = session.run([model.final_state, top_k_op], {
            model.input_data: values[0],
            model.targets: values[1],
            model.initial_state: state
        })
        if total % (config.batch_size * config.input_seq_length * 10) == 0:
            print("Processed %d" % total)
            sys.stdout.flush()

        total += len(result)
        correct += result.sum()

    print("Accuracy: %f" % (float(correct) / total))


def preprocess(data_path, config):
    train_path = os.path.join(data_path, "train_files.txt")
    valid_path = os.path.join(data_path, "valid_files.txt")
    train_raw = pyreader.read_data(data_path, train_path)
    word_to_id = pyreader.build_vocab(train_raw, config.oov_prob, config.oov_threshold)
    outpath = os.path.join(data_path, "mapping.map")
    with open(outpath, "wb") as f:
        pickle.dump(word_to_id, f)

    print("Vocab size: %d" % len(word_to_id))
    print("Generated file %s" % outpath)

    train_raw = None
    gc.collect()

    train_data = pyreader.get_data(data_path, train_path, config.input_seq_length, word_to_id)
    partition_and_write(train_data, os.path.join(data_path, "all_train_data.dat"), config.max_partition_size)

    valid_data = pyreader.get_data(data_path, valid_path, config.input_seq_length, word_to_id)
    partition_and_write(valid_data, os.path.join(data_path, "all_valid_data.dat"), config.max_partition_size)


def partition_and_write(data, filename_base, max_partition_size):
    num_examples = len(data[0])
    num_partitions = num_examples // max_partition_size + 1
    print("File: %s\nNumber of examples: %d\nNumber of partitions: %d" % (filename_base, num_examples, num_partitions))

    for partition in range(num_partitions):
        suffix = ".part" + str(partition)
        with open(filename_base + suffix, "wb") as f:
            start = partition*max_partition_size
            end = (partition+1)*max_partition_size

            pickle.dump(data[:, start:end], f)


if __name__ == "__main__":
    config = DebugConfig() if FLAGS.debug else ModelConfig()

    config.input_seq_length = FLAGS.seq_length
    config.output_seq_length = FLAGS.seq_length
    config.batch_size = FLAGS.batch_size
    config.max_partition_size = FLAGS.max_partition_size
    config.copy_temp = FLAGS.copy_temp

    if FLAGS.train:
        train(FLAGS.data_path, config)

    if FLAGS.test:
        test(FLAGS.data_path, config)

    if FLAGS.preprocess:
        preprocess(FLAGS.data_path, config)

    if not FLAGS.train and not FLAGS.test and not FLAGS.preprocess:
        print("Neither train, test nor preprocess has been specified, so not running anything")
