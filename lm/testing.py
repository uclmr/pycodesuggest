import ast
import os
import pickle
import sys
import threading
import tokenize
from glob import glob
import parser
import numpy as np

import gc
import tensorflow as tf
import time

import astwalker
import datawriter
import pyreader
from model import BasicModel
from normalisation import get_source_tree


def read_data(path):
    python_files = [y for x in os.walk(path) for y in glob(os.path.join(x[0], '*.py'))]
    file_count = len(python_files)
    line_count = 0

    for filename in python_files:
        try:
            f = open(filename)
            for _ in f:
                line_count += 1
            f.close()
        except:
            print("Skipping file filename due to %s" % sys.exc_info()[0])

    return file_count, line_count


def ast_test():
    '''path = "/Users/avishkar/pythonRepos/debug/test/fibonacci.py"
    with open(path, "r") as f:
        for line in f.readlines():
            parsed = parser.expr(line)
            print(parsed)'''

    tree = astor.parsefile("/Users/avishkar/pythonRepos/debug/test/fibonacci.py")
    print(astor.dump(tree))


def data_test():
    train_path = os.path.join(path, "train_files.txt")
    with open(train_path) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    filename_queue = tf.train.string_input_producer(python_files)
    reader = tf.TextLineReader()
    key, value = reader.read(filename_queue)
    with tf.Session() as sess:
        coord = tf.train.Coordinator()
        init_op = tf.initialize_all_variables()
        sess.run(init_op)
        threads = tf.train.start_queue_runners(coord=coord)

        try:
            while not coord.should_stop():
                i, t = sess.run([key, value])
                print((i, t))

        except tf.errors.OutOfRangeError:
            print("Completed training for %d epochs, %d steps" % (0, 0))
        finally:
            coord.request_stop()

        coord.request_stop()
        coord.join(threads)





# Queuing implementation
def train_2(data_path, config):
    train_path = os.path.join(data_path, "train_files.txt")

    with open(os.path.join(data_path, "mapping.map"), "rb") as dict_file:
        word_to_id = pickle.load(dict_file)

    vocab_size = len(word_to_id)
    print("Vocab size: %d" % vocab_size)
    sys.stdout.flush()

    config.vocab_size = vocab_size

    with tf.Graph().as_default(), tf.Session() as session:
        initializer = tf.random_uniform_initializer(-config.init_scale,
                                                    config.init_scale)
        with tf.variable_scope("model", reuse=None, initializer=initializer):
            m = Model(is_training=True, config=config)

        init = tf.initialize_all_variables()
        session.run(init)

        coord = tf.train.Coordinator()

        def enqueue_data():
            return pyreader.load_data_into_queue(data_path, train_path, session, m, config.input_seq_length, word_to_id)

        threads = [threading.Thread(target=enqueue_data)]
        threads[0].start()

        state = session.run(m.initial_state)
        step = 0

        try:
            while not coord.should_stop():
                start_time = time.time()
                feed_dict = {
                    m.initial_state: state
                }
                _, state, current_loss = session.run([m.train_op, m.final_state, m.loss], feed_dict=feed_dict)
                current_loss = sum(current_loss)
                if step % 100 == 0:
                    print('Step %d: loss = %.2f (%.3f sec)' % (step, current_loss,
                                                               time.time() - start_time))
                step += 1
        except tf.errors.OutOfRangeError:
            print("Completed training for %d epochs, %d steps" % (config.max_epoch, step))
        finally:
            coord.request_stop()

        coord.join(threads)
        session.close()


def process_data(data_path, config):
    def process(prefix, word_to_id=None):
        path = os.path.join(data_path, prefix + "_files.txt")
        raw = pyreader.read_data(data_path, path)
        if word_to_id is None:
            word_to_id = pyreader.build_vocab(raw, config.oov_prob, config.oov_threshold)
            vocab_size = len(word_to_id)
            print("Vocab size: %d" % vocab_size)
            # Write word_to_id mapping
            with open(os.path.join(data_path, "mapping.map"), "wb") as f:
                pickle.dump(word_to_id, f)

        data = pyreader.get_data(raw, config.input_seq_length, word_to_id)
        datawriter.write_data(data, os.path.join(data_path, prefix + "_data.tfrecords"))
        return word_to_id

    mapping = process("train", None)
    print("Processed training data")
    gc.collect()
    process("valid", mapping)
    print("Processed validation data")
    gc.collect()
    process("test", mapping)
    print("Processed test data")


'''
    # Begin MODEL queue code
    q = tf.FIFOQueue(config.batch_size*config.input_seq_length*5,
                     [tf.int32, tf.int32],
                     shapes=[[config.input_seq_length], [config.output_seq_length]])

    self._enqueue_op = q.enqueue([self._input_data, self._targets])

    input_data, targets = q.dequeue_many(config.batch_size)
    # End queue code
'''


def load_data_into_queue(path, listfile, session, model, seq_length, word_to_id):
    with open(listfile) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    for filename in python_files:
        try:
            f = open(filename)
            tokens = tokenize.generate_tokens(f.readline)
            raw_data = [pyreader.preprocess(tokenType, tokenVal) for tokenType, tokenVal, _, _, _ in tokens
                        if tokenType != tokenize.COMMENT and
                        not tokenVal.startswith("'''") and
                        not tokenVal.startswith('"""')]

            all_data = [word_to_id.get(word, 0) for word in raw_data]

            num_sequences = len(all_data) // seq_length

            for i in range(0, num_sequences - 1):
                x = np.array(all_data[i * seq_length:(i + 1) * seq_length])
                y = np.array(all_data[i * seq_length + 1:(i + 1) * seq_length + 1])
                session.run(model.enqueue_op, feed_dict={
                    model.input_data: x,
                    model.targets: y
                })

        except:
            print("Error when tokenizing %s: %s" % (filename, sys.exc_info()[0]))


class Test123:
    def __init__(self):
        self.prop1 = "Hello"
        self.prop2 = None


def testing():

    c = Test123()
    if c.prop1:
        print("Prop1")
    if c.prop2:
        print("Prop2")
    if c.prop3:
        print("Prop3")

    path = "/Volumes/SAMSUNG/pythonRepos"
    file = 'pantsbuild/pants/src/python/pants/util/xml_parser.py'
    source, tree = get_source_tree(os.path.join(path, file.strip()))
    walker = astwalker.ASTWalker()
    walker.walk(tree)


if __name__ == "__main__":
    #path = "/Volumes/SAMSUNG/pythonRepos"
    #file_count, line_count = read_data(path)
    #print("File count: %d" % file_count)
    #print("Line count: %d" % line_count)
    #ast_test()

    testing()

