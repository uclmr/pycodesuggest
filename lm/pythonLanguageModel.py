from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import evaluation
import prebatcher
import pyreader
import tensorflow as tf
import pickle
import os
import sys
import shutil
import tempfile
import datetime

from Trainer import Trainer
from tfrnn.batcher import QueuedSequenceBatcher, PreBatched
from tfrnn.hooks import SpeedHook, LossHook, SaveModelHook
from hooks import PerplexityHook

from tfrnn.util import save_model
from model import BasicModel, AttentionModel, AttentionModel2
from glob import iglob

flags = tf.flags

flags.DEFINE_string("data_path", "/Users/avishkar/pythonRepos", "data path")
flags.DEFINE_boolean("train", False, "train the model")
flags.DEFINE_boolean("test", False, "test the model")
flags.DEFINE_boolean("preprocess", False, "Proprocess data")
flags.DEFINE_boolean("prebatch", False, "Pre-batch and split the data")
flags.DEFINE_boolean("vocab", False, "Generate vocab")
flags.DEFINE_string("list_file", "train_files.txt", "Name of the list file found in data_path")
flags.DEFINE_string("vocab_file", "mapping.map", "Name of the vocab file in data_path")
flags.DEFINE_string("output_file", None, "Name of the output file")
flags.DEFINE_boolean("debug", False, "Use debug config")
flags.DEFINE_integer("seq_length", 100, "Sequence length")
flags.DEFINE_integer("batch_size", 100, "Batch size")
flags.DEFINE_integer("num_partitions", None, "Data partitions")
flags.DEFINE_boolean("use_prebatched", True, "Use prebatched data")
flags.DEFINE_boolean("copy_temp", False, "Copy data to local temp directory")
flags.DEFINE_integer("oov_threshold", None, "Out of vocabulary threshold")
flags.DEFINE_integer("epochs", None, "Number of epochs to run")

FLAGS = flags.FLAGS

####################################
#            CONFIG                #
####################################


class ModelConfig(object):
    init_scale = 0.1
    max_grad_norm = 5
    num_layers = 1
    hidden_size = 200
    input_size = 200
    max_epoch = 10
    keep_prob = 0.9
    beam_width = 3
    oov_threshold = 20
    oov_prob = 1
    debug = False
    num_samples = 100
    status_iterations = 1000
    batch_size = 1
    input_seq_length = 1
    output_seq_length = 1
    max_attention = 10


class DebugConfig(object):
    init_scale = 0.1
    max_grad_norm = 5
    num_layers = 1
    hidden_size = 5
    input_size = 5
    max_epoch = 1
    keep_prob = 0.9
    beam_width = 3
    oov_threshold = 0
    oov_prob = 0.5
    debug = True
    num_samples = 100
    status_iterations = 100
    max_attention = 5


####################################
def train(data_path, config):
    testconfig = ModelConfig()

    with tf.Graph().as_default(), tf.Session() as session:
        word_to_id_path = os.path.join(data_path, config.vocab_file)
        with open(word_to_id_path, "rb") as f:
            word_to_id = pickle.load(f)

        vocab_size = len(word_to_id)
        print("Vocab size: %d" % vocab_size)
        sys.stdout.flush()

        train_pattern = 'prebatched_train_data.part*' if config.use_prebatched else 'all_train_data.dat.part*'
        valid_pattern = 'prebatched_valid_data.part*' if config.use_prebatched else 'all_valid_data.dat.part*'

        def get_file_list(pattern, description):
            files = [y for x in os.walk(data_path) for y in iglob(os.path.join(x[0], pattern))]
            print("Found %d%s partitions for %s data"
                  % (len(files), " prebatched" if config.use_prebatched else "", description))
            if config.num_partitions:
                print("But only using %d due to num_partitions parameter" % config.num_partitions)
            files = files[:config.num_partitions]
            return files

        train_files = get_file_list(train_pattern, "train")
        valid_files = get_file_list(valid_pattern, "valid")

        if config.copy_temp:
            temp_dir = tempfile.mkdtemp()
            print("Copying data files to %s" % temp_dir)
            train_files = copy_temp_files(train_files, temp_dir)
            valid_files = copy_temp_files(valid_files, temp_dir)

        config.vocab_size = vocab_size
        testconfig.vocab_size = vocab_size

        train_batcher = PreBatched(train_files, config.batch_size, description="train") if config.use_prebatched \
            else QueuedSequenceBatcher(train_files, config.input_seq_length, config.batch_size, description="train")
        valid_batcher = PreBatched(valid_files, config.batch_size, description="valid") if config.use_prebatched \
            else QueuedSequenceBatcher(valid_files, config.input_seq_length, config.batch_size, description="valid")

        initializer = tf.random_uniform_initializer(-config.init_scale,
                                                    config.init_scale)
        with tf.variable_scope("model", reuse=None, initializer=initializer):
            m = AttentionModel(is_training=True, config=config)
            # m = BasicModel(is_training=True, config=config)
        with tf.variable_scope("model", reuse=True, initializer=initializer):
            mvalid = AttentionModel(is_training=False, config=config)
            # mvalid = BasicModel(is_training=False, config=config)
            # mtest = BasicModel(is_training=False, config=testconfig)

        summary_writer = tf.train.SummaryWriter("./out/save", graph=session.graph)
        valid_perplexity = PerplexityHook(summary_writer, mvalid, valid_batcher)
        # test_generator = GeneratorHook(mtest, word_to_id)

        hooks = [
            SpeedHook(summary_writer, config.status_iterations, config.batch_size),
            LossHook(summary_writer, config.status_iterations),
            valid_perplexity,
            # SaveModelHook("./out/model/savetemp/", 0, 1),
            # test_generator
        ]

        trainer = Trainer(m.optimizer, config.max_epoch, hooks, m, m.train_op)
        trainer(train_batcher, m.loss, session)

        saver = tf.train.Saver(tf.trainable_variables())
        print("Saving model...")
        save_model(saver, session, './out/modeltemp/', m.predict, config)

        if config.copy_temp:
            shutil.rmtree(temp_dir)


def copy_temp_files(files, temp_dir):
    temp_files = []
    for file in files:
        target_file = os.path.split(file)[1]
        target_file = os.path.join(temp_dir, target_file)
        shutil.copy2(file, target_file)
        temp_files.append(target_file)
    return temp_files


def test2(data_path, config):
    evaluation.eval(data_path, config)

'''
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
            model = BasicModel(is_training=False, config=config)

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
'''


def preprocess(data_path, config):
    if config.output_file is None:
        print("Output file parameter needed, aborting...")
        sys.exit()

    word_to_id_path = os.path.join(data_path, config.vocab_file)
    with open(word_to_id_path, "rb") as f:
        word_to_id = pickle.load(f)

    list_file = os.path.join(data_path, config.list_file)
    data = pyreader.get_data(data_path, list_file, config.input_seq_length, word_to_id)
    write_partitions(pyreader.partition_data(data, config.num_partitions),
                     os.path.join(data_path, config.output_file))

    # DEBUGGING
    inv_map = {v: k for k, v in word_to_id.items()}
    counter = 0
    for datum in data:
        tokens = [inv_map[j].replace("\n", "<NEWLINE>") for i in datum.inputs for j in i]
        flags = [flag for f in datum.var_flags for flag in f]
        with open("/Users/avishkar/output" + str(counter) + ".txt", "w") as f:
            for pair in zip(tokens, flags):
                f.write("%s : %s\n" % pair)
        counter += 1



def write_partitions(partitions, filename_base):
    print("File: %s\nNumber of partitions: %d" % (filename_base, len(partitions)))

    counter = 0
    for partition_key in partitions:
        suffix = ".part" + str(counter)
        with open(filename_base + suffix, "wb") as f:
            pickle.dump(partitions[partition_key], f)
        counter += 1


def prebatch(data_path, config):
    prebatcher.prebatch(data_path, config)


def vocab(data_path, config):
    print("Generating vocab file %s from from files in %s" % (config.vocab_file, config.list_file))
    list_file = os.path.join(data_path, config.list_file)
    data_raw, _ = pyreader.read_data(data_path, list_file)
    data_raw = [[t[0] for t in file_tokens] for file_tokens in data_raw]
    word_to_id = pyreader.build_vocab(data_raw, config.oov_prob, config.oov_threshold)
    outpath = os.path.join(data_path, config.vocab_file)
    with open(outpath, "wb") as f:
        pickle.dump(word_to_id, f)

    print("Vocab size: %d" % len(word_to_id))
    print("Generated file %s" % outpath)


mode_flags = {
    "train": (FLAGS.train, train),
    "test": (FLAGS.test, test2),
    "preprocess": (FLAGS.preprocess, preprocess),
    "prebatch": (FLAGS.prebatch, prebatch),
    "vocab": (FLAGS.vocab, vocab)
}

override_flags = {
    "epochs": "max_epoch",
    "oov_threshold": "oov_threshold"
}

flag_validations = {
    "batch_size>1": (lambda flags: flags.batch_size > 1, "Batch size must be larger than 1")
}


def validate_flags():
    for validation in flag_validations.values():
        if not validation[0](FLAGS):
            print("Configuration error: %s" % validation[1])
            sys.exit()


if __name__ == "__main__":
    validate_flags()
    config = DebugConfig() if FLAGS.debug else ModelConfig()

    config.input_seq_length = FLAGS.seq_length
    config.output_seq_length = FLAGS.seq_length
    config.batch_size = FLAGS.batch_size
    config.num_partitions = FLAGS.num_partitions
    config.copy_temp = FLAGS.copy_temp
    config.list_file = FLAGS.list_file
    config.vocab_file = FLAGS.vocab_file
    config.output_file = FLAGS.output_file
    config.use_prebatched = FLAGS.use_prebatched

    for flag in mode_flags:
        if mode_flags[flag][0]:
            print("Running %s" % flag)
            t0 = datetime.datetime.now()
            mode_flags[flag][1](FLAGS.data_path, config)
            t1 = datetime.datetime.now()
            print("Completed %s, total time taken: %s" % (flag, t1 - t0))

    for flag in override_flags:
        if getattr(FLAGS, flag):
            setattr(config, override_flags[flag], getattr(FLAGS, flag))

    if all(not flag[0] for flag in mode_flags.values()):
        print("No valid run mode argument specified, not doing anything")
        print("You must specify one of %s " % ", ".join(mode_flags.keys()))
