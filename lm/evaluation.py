import pickle
import os
import tensorflow as tf

from hooks import GeneratorHook
from model import BasicModel
from tfrnn.util import load_model


def eval(data_path, config):
    with open(os.path.join(data_path, "mapping.map"), "rb") as dict_file:
        word_to_id = pickle.load(dict_file)

    config.vocab_size = len(word_to_id)
    print("Vocab size: %d" % config.vocab_size)
    generate_samples(config, word_to_id)


def generate_samples(config, word_to_id):
    with tf.Graph().as_default(), tf.Session() as session:
        with tf.variable_scope("model"):
            model = BasicModel(is_training=False, config=config)

        model_path = './out/model/latest/'
        load_model(session, model_path)
        generator = GeneratorHook(model, word_to_id, sample_length=50)
        generator(session, 1, 0, model.logits, 0, 0)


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


