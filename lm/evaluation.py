import pickle
import os
import shutil

import tensorflow as tf
import tempfile
import numpy as np

import pyreader
from Trainer import get_initial_state, construct_feed_dict, extract_results, get_evals
from hooks import GeneratorHook, PerplexityHook, TopKAccuracyHook
from pyreader import oov_id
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
        if model.is_attention_model:
            vis = AttentionVisualiser(generator_model, word_to_id, data_path)
            vis(session)

        if config.copy_temp:
            shutil.rmtree(temp_dir)


class AttentionVisualiser:
    def __init__(self, model, map, data_path):
        if model.seq_length != 1 or model.batch_size != 1:
            raise ValueError("Attention Visualiser only works with a model with a batch size and sequence length of 1")

        self.model = model
        self.map = map
        self.inverse_map = {v: k for k, v in map.items()}
        self.data_path = data_path

        self.test_cases = [
            ["class", "MyClass", ":", "\n", "    ", "def", "__init__", "(",
             "self", ",", "model", ")", ":", "\n", "        ", "self", "."]
        ]
        self.var_masks = [
            [0, 0, 0, 0, 0, 0, 1, 0,
             0, 0, 1, 0, 0, 0, 0, 0, 0]
        ]
        self.test_cases = [[self.map.get(t, oov_id) for t in testcase] for testcase in self.test_cases]
        self.test_files = ['debug/PyRepo.py']

    def __call__(self, session):
        test_file_containers = []
        if self.test_files:
            test_file_containers = pyreader.get_data(self.data_path, self.test_files, 1, self.map)

        data = list(zip(self.test_cases, self.var_masks)) + \
            list(zip([c.inputs[0] for c in test_file_containers], [c.var_flags[0] for c in test_file_containers]))

        for testcase, var_mask in data:
            if len(testcase) != len(var_mask):
                raise ValueError("Length of testcase does not match corresponding variable mask: %s" % testcase)

            evals = get_evals([self.model.predict], self.model)
            state, att_states = get_initial_state(self.model)

            for token, var_mask in zip(testcase, var_mask):
                data = (np.array([[token]]), np.array([[1]]), np.array([[var_mask]]), np.array([1]))
                feed_dict = construct_feed_dict(self.model, data, state, att_states)
                results = session.run(evals, feed_dict=feed_dict)
                _, state, att_states, att_vec, lambda_vec = extract_results(results, evals, 1, self.model)
                print("Token: %s\nAttention weights: %s\nLambda: %s" %
                      (self.inverse_map[token], att_vec, lambda_vec))
