import tokenize
import os
import collections
import numpy as np
import sys
import random


number_token = "§NUM§"


# Reads and tokensises all python files in the given path
def read_data(path, listfile, char_level=0):
    with open(listfile) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    tokens = []
    for filename in python_files:
        try:
            f = open(filename)
            tokens.extend(tokenize.generate_tokens(f.readline))
        except:
            print("Error when tokenizing %s: %s" % (filename, sys.exc_info()[0]))

    raw_data = [preprocess(tokenType, tokenVal) for tokenType, tokenVal, _, _, _ in tokens
                if tokenType != tokenize.COMMENT and
                not tokenVal.startswith("'''") and
                not tokenVal.startswith('"""')]

    if char_level == 1:
        raw_data = [char for token in raw_data for char in list(token)]

    return raw_data


def preprocess(tokentype, tokenval):
    if tokentype == tokenize.NUMBER:
        return number_token

    return tokenval


def build_vocab(data, oov_prob, oov_threshold):
    counter = collections.Counter(data)
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    # remove words that occur once with probability oov_prob, effectively making them OOV
    count_pairs = [p for p in count_pairs if p[1] > oov_threshold or random.random() < oov_prob]

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(1, len(words) + 1)))
    word_to_id["§OOV§"] = 0
    return word_to_id


def get_data(raw_data, seq_length, word_to_id):
    all_data = [word_to_id.get(word, 0) for word in raw_data]

    num_sequences = len(all_data) // seq_length
    input_data = np.zeros([num_sequences, seq_length]).astype("int32")
    targets = np.zeros([num_sequences, seq_length]).astype("int32")

    for i in range(0, num_sequences - 1):
        x = all_data[i * seq_length:(i + 1) * seq_length]
        y = all_data[i * seq_length + 1:(i + 1) * seq_length + 1]
        input_data[i, :] = x
        targets[i, :] = y

    data = np.array([input_data, targets])
    return data



