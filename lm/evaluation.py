import pickle
import os
import shutil
import copy

import tensorflow as tf
import tempfile

from hooks import GeneratorHook, PerplexityHook, TopKAccuracyHook
from tfrnn.batcher import PreBatched, QueuedSequenceBatcher
from tfrnn.util import load_model
from utils import get_file_list, copy_temp_files, create_model, copy_flags, FlagWrapper


def eval(data_path, config):
    if not config.model_path:
        raise ValueError("model_path parameter is required when testing")

    with open(os.path.join(data_path, "mapping.map"), "rb") as dict_file:
        word_to_id = pickle.load(dict_file)

    with open(os.path.join(config.model_path, "config.pkl"), "rb") as config_file:
        model_config_dict = pickle.load(config_file)
        model_config = FlagWrapper(model_config_dict)

    config.vocab_size = len(word_to_id)
    print("Vocab size: %d" % config.vocab_size)
    run_tests(config, model_config, data_path, word_to_id)


def run_tests(config, model_config, data_path, word_to_id):
    with tf.Graph().as_default(), tf.Session() as session:
        generator_config = copy_flags(model_config)
        generator_config.seq_length = 1
        generator_config.batch_size = 1

        with tf.variable_scope("model", reuse=None):
            model = create_model(model_config, False)
        with tf.variable_scope("model", reuse=True):
            generator_model = create_model(generator_config, False)

        init = tf.initialize_all_variables()
        session.run(init)
        load_model(session, config.model_path)

        print("Sample generation:")
        generator = GeneratorHook(generator_model, word_to_id, sample_length=50)
        generator(session, 1, 0, generator_model.logits, 0, 0)

        test_pattern = 'prebatched_test_data.part*' if config.use_prebatched else 'all_test_data.dat.part*'
        files = get_file_list(config, data_path, test_pattern, "test")

        if config.copy_temp:
            temp_dir = tempfile.mkdtemp()
            print("Copying data files to %s" % temp_dir)
            files = copy_temp_files(files, temp_dir)

        batcher = PreBatched(files, config.batch_size, description="test") if config.use_prebatched \
            else QueuedSequenceBatcher(files, config.seq_length, config.batch_size, description="test")

        perplexity = PerplexityHook(None, model, batcher)
        perplexity(session, 1, 0, model.logits, 0, 0)
        accuracy = TopKAccuracyHook(None, model, batcher, [1, 5])
        accuracy(session, 1, 0, model.logits, 0, 0)

        if config.copy_temp:
            shutil.rmtree(temp_dir)







