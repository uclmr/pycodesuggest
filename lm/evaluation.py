import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import tensorflow as tf
import tempfile
import numpy as np
from matplotlib.colors import NoNorm

import pyreader
from Trainer import get_initial_state, construct_feed_dict, extract_results, get_evals
from hooks import GeneratorHook, PerplexityHook, TopKAccuracyHook
from pyreader import oov_id
from tfrnn.batcher import PreBatched, QueuedSequenceBatcher
from tfrnn.util import load_model
from utils import *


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
        generator = GeneratorHook(generator_model, word_to_id, model_config.attention, sample_length=50)
        generator(session, 1, 0, generator_model.logits, 0, 0)

        test_pattern = config.data_pattern.replace("{-type-}", "test") + ".part*"
        files = get_file_list(config, data_path, test_pattern, "test")

        if config.copy_temp:
            temp_dir = tempfile.mkdtemp()
            print("Copying data files to %s" % temp_dir)
            files = copy_temp_files(files, temp_dir)

        batcher = PreBatched(files, config.batch_size, description="test") if config.use_prebatched \
            else QueuedSequenceBatcher(files, config.seq_length, config.batch_size, description="test",
                                       attns=model_config.attention)

        # perplexity = PerplexityHook(None, model, batcher)
        # perplexity(session, 1, 0, model.logits, 0, 0)
        # accuracy = TopKAccuracyHook(None, model, batcher, [1, 5])
        # accuracy(session, 1, 0, model.logits, 0, 0)
        if model.is_attention_model:
            vis = AttentionVisualiser(generator_model, word_to_id, data_path,
                                      model_config.max_attention, model_config.attention)
            vis(session)

        if config.copy_temp:
            shutil.rmtree(temp_dir)


class AttentionVisualiser:
    def __init__(self, model, map, data_path, max_attention, attns):
        if model.seq_length != 1 or model.batch_size != 1:
            raise ValueError("Attention Visualiser only works with a model with a batch size and sequence length of 1")

        self.model = model
        self.map = map
        self.inverse_map = {v: k for k, v in map.items()}
        self.data_path = data_path
        self.max_attention = max_attention
        self.attns = attns

        '''
        self.test_cases = [
            ["class", "MyClass", ":", "\n", "    ", "def", "__init__", "(",
             "self", ",", "model", ")", ":", "\n", "        ", "self", "."]
        ]
        self.var_masks = [
            [0, 0, 0, 0, 0, 0, 1, 0,
             0, 0, 1, 0, 0, 0, 0, 0, 0]
        ]
        '''
        self.test_cases = []
        self.var_masks = []
        self.test_cases = [[self.map.get(t, oov_id) for t in testcase] for testcase in self.test_cases]
        # self.test_files = ['mher/flower/pavement.py']
        self.test_files = ['debug/PyRepo.py']

    def __call__(self, session):
        max_attention = self.max_attention

        class PlotContainer:
            def __init__(self, plot_data, lambda_data, tokens, vars):
                self.plot_data = plot_data
                self.lambda_data = lambda_data
                self.vars = [""]*(max_attention-len(vars)) + list(vars)
                self.tokens = tokens

        test_file_containers = []
        if self.test_files:
            test_file_containers = pyreader.get_data(self.data_path, self.test_files, 1, self.map)

        data = list(zip(self.test_cases, self.var_masks)) + \
            list(zip((list(flatmap(identity_map, c.inputs)) for c in test_file_containers),
                     (list(flatmap(identity_map, c.var_flags)) for c in test_file_containers)))

        for testcase, var_mask in data:
            if len(testcase) != len(var_mask):
                raise ValueError("Length of testcase does not match corresponding variable mask: %s" % testcase)

            print("----------Test case----------\n")
            evals = get_evals([self.model.predict], self.model)
            state, att_states, att_counts = get_initial_state(self.model)

            current_plot_data = None
            current_lambda_data = None
            current_tokens = []
            attns = []
            plots = []
            prev_mask = False

            for i, (token, mask) in enumerate(zip(testcase, var_mask)):
                att_mask = attention_masks(self.attns, [mask], 1)
                data = (np.array([[token]]), np.array([[1]]), np.array([att_mask]), np.array([1]))
                feed_dict = construct_feed_dict(self.model, data, state, att_states, att_counts)
                results = session.run(evals, feed_dict=feed_dict)
                prediction, state, att_states, att_counts, att_vec, lambda_vec = \
                    extract_results(results, evals, 1, self.model)
                predicted = np.argmax(prediction)

                if prev_mask:
                    # Save the current container
                    plots.append(PlotContainer(current_plot_data, current_lambda_data, current_tokens, attns))
                    current_plot_data = None
                    current_lambda_data = None
                    current_tokens = []

                    # Add the variable to the next container's attention
                    if len(attns) >= self.max_attention:
                        attns = attns[1:]
                    attns.append(prev_token)

                prev_mask = mask
                prev_token = self.inverse_map[token]

                plot_data = np.array([att_vec[0][0]])
                lambda_data = np.array(lambda_vec)
                current_plot_data = plot_data \
                    if current_plot_data is None else np.concatenate([current_plot_data, plot_data])

                current_lambda_data = lambda_data \
                    if current_lambda_data is None else np.concatenate([current_lambda_data, lambda_data])

                current_token = "%s%s" % ("(*)" if mask else "", self.inverse_map[token])
                current_tokens.append(current_token)
                # print("%s : %s" % (current_token, lambda_vec))

            fig, axes = plt.subplots(len(plots), 2, sharey="row", gridspec_kw={
                'width_ratios': [self.max_attention, 2],
                'height_ratios': [len(plot.plot_data) for plot in plots]
            })

            fig.set_size_inches(int(self.max_attention/1.5), int(sum([len(plot.plot_data) for plot in plots])/3))
            fig.tight_layout(pad=1.2)

            def plot_heatmap(ax, data, x_labels, y_labels, rotate=0):
                heatmap = ax.pcolor(data, cmap=plt.cm.Blues, norm=NoNorm())

                # put the major ticks at the middle of each cell
                ax.set_xticks(np.arange(data.shape[1])+0.5, minor=False)
                ax.set_yticks(np.arange(data.shape[0])+0.5, minor=False)

                ax.xaxis.tick_top()
                ax.set_xticklabels(x_labels, minor=False, rotation=rotate)
                ax.set_yticklabels(y_labels, minor=False)

            for i, plot in enumerate(plots):
                plot_heatmap(axes[i, 0], plot.plot_data, plot.vars, plot.tokens, 90)
                plot_heatmap(axes[i, 1], plot.lambda_data, ["LM", "Att"], plot.tokens)
                axes[i, 0].invert_yaxis()

            plt.savefig('./out/attention.png')
            print("Generated file attention.png")
