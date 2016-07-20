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
from tfrnn.hooks import SpeedHook, LossHook
from hooks import PerplexityHook, TopKAccuracyHook

from tfrnn.util import save_model, load_model
from model import BasicModel, AttentionModel, AttentionOverOutputModel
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
flags.DEFINE_integer("oov_threshold", 10, "Out of vocabulary threshold")
flags.DEFINE_integer("epochs", 50, "Number of epochs to run")
flags.DEFINE_boolean("attention", False, "Use the attention model")
flags.DEFINE_string("attention_variant", None, "Variation of attention model to use. Possible values are: "
                                               "input, output")
flags.DEFINE_float("init_scale", 0.1, "Initialisation scale")
flags.DEFINE_integer("max_grad_norm", 5, "Maximum norm for gradients")
flags.DEFINE_integer("num_layers", 1, "Number of LSTM layers")
flags.DEFINE_integer("hidden_size", 200, "Size of hidden state")
flags.DEFINE_float("keep_prob", 0.9, "1 - probability of dropout of input")
flags.DEFINE_integer("num_samples", 100, "Number of samples for sampled softmax")
flags.DEFINE_boolean("status_iterations", 1000, "Number of iterations before status messages are displayed")
flags.DEFINE_integer("max_attention", 10, "Maximum size of attention matrix")
flags.DEFINE_float("learning_rate", 1.0, "Gradient Descent Learning Rate")
flags.DEFINE_float("lr_decay", 0.9, "Learning rate decay factor")
flags.DEFINE_string("model_path", None, "Model parameters to load. If train=True, "
                                        "will continue training from these parameters. If test=True,"
                                        "will test using these model parameters")

FLAGS = flags.FLAGS


def train(data_path, config):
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

            if len(files) == 0:
                print("No partitions found for %s data, can't run training...")
                sys.exit()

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

        train_batcher = PreBatched(train_files, config.batch_size, description="train") if config.use_prebatched \
            else QueuedSequenceBatcher(train_files, config.seq_length, config.batch_size, description="train")
        valid_batcher = PreBatched(valid_files, config.batch_size, description="valid") if config.use_prebatched \
            else QueuedSequenceBatcher(valid_files, config.seq_length, config.batch_size, description="valid")

        t0 = datetime.datetime.now()
        initializer = tf.random_uniform_initializer(-config.init_scale, config.init_scale)

        def create_model(is_training):
            if (config.attention and not config.attention_variant) \
                    or (config.attention and config.attention_variant not in ["input", "output"]):
                raise ValueError("Must specify a valid value for attention_variant when attention flag is set")

            if config.attention and config.attention_variant == "input":
                return AttentionModel(is_training=is_training, config=config)
            elif config.attention and config.attention_variant == "output":
                return AttentionOverOutputModel(is_training=is_training, config=config)
            else:
                return BasicModel(is_training=is_training, config=config)

        with tf.variable_scope("model", reuse=None, initializer=initializer):
            m = create_model(True)
        with tf.variable_scope("model", reuse=True, initializer=initializer):
            mvalid = create_model(False)

        summary_writer = tf.train.SummaryWriter("./out/save", graph=session.graph)
        valid_perplexity = PerplexityHook(summary_writer, mvalid, valid_batcher)
        train_accuracy = TopKAccuracyHook(summary_writer, m, train_batcher, [1, 5])
        valid_accuracy = TopKAccuracyHook(summary_writer, mvalid, valid_batcher, [1, 5])
        # test_generator = GeneratorHook(mtest, word_to_id)

        hooks = [
            SpeedHook(summary_writer, config.status_iterations, config.batch_size),
            LossHook(summary_writer, config.status_iterations),
            valid_perplexity,
            train_accuracy,
            valid_accuracy
            # SaveModelHook("./out/model/savetemp/", 0, 1),
            # test_generator
        ]
        t1 = datetime.datetime.now()
        print("Building models took: %s" % (t1 - t0))

        load_func = None
        if config.model_path is not None:
            load_func = lambda: load_model(session, config.model_path)
            print("Continuing training from model: %s" % config.model_path)

        trainer = Trainer(m.optimizer, config.epochs, hooks, m, m.train_op)
        trainer(train_batcher, m.loss, session, config.learning_rate, config.lr_decay, load_func)

        saver = tf.train.Saver(tf.trainable_variables())
        print("Saving model...")
        save_model(saver, session, '/Users/avishkar/out/model/', m.predict, config)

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
    data = pyreader.get_data(data_path, list_file, config.seq_length, word_to_id)
    write_partitions(pyreader.partition_data(data, config.num_partitions),
                     os.path.join(data_path, config.output_file))

    # DEBUGGING
    '''
    inv_map = {v: k for k, v in word_to_id.items()}
    counter = 0
    for datum in data:
        tokens = [inv_map[j].replace("\n", "<NEWLINE>") for i in datum.inputs for j in i]
        flags = [flag for f in datum.var_flags for flag in f]
        with open("/Users/avishkar/output" + str(counter) + ".txt", "w") as f:
            for pair in zip(tokens, flags):
                f.write("%s : %s\n" % pair)
        counter += 1
    '''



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
    word_to_id = pyreader.build_vocab(data_raw, config.oov_threshold)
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

flag_validations = {
    "batch_size>1": (lambda flags: flags.batch_size > 1, "Batch size must be larger than 1")
}


def validate_flags():
    for validation in flag_validations.values():
        if not validation[0](FLAGS):
            print("Configuration error: %s" % validation[1])
            sys.exit()


def print_flags(flags):
    for flag in flags.__flags:
        val = getattr(flags, flag)
        if not isinstance(val, bool) or val:
            print("%s=%s" % (flag, val))
    print()
    print()


if __name__ == "__main__":
    validate_flags()
    print_flags(FLAGS)

    for flag in mode_flags:
        if mode_flags[flag][0]:
            print("Running %s\n-------------\n" % flag)
            t0 = datetime.datetime.now()
            mode_flags[flag][1](FLAGS.data_path, FLAGS)
            t1 = datetime.datetime.now()
            print("Completed %s, total time taken: %s" % (flag, t1 - t0))

    if all(not flag[0] for flag in mode_flags.values()):
        print("No valid run mode argument specified, not doing anything")
        print("You must specify one of %s " % ", ".join(mode_flags.keys()))
