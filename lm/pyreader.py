import tokenize
import os
import collections
import numpy as np
import sys
import random


number_token = "§NUM§"


# Reads and tokensises all python files in the given path
def read_data(path, listfile, word_to_id=None):
    with open(listfile) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    mapping = (lambda x: x) if word_to_id is None else (lambda x: word_to_id.get(x, 0))

    data = []
    for filename in python_files:
        try:
            f = open(filename)
            tokens = tokenize.generate_tokens(f.readline)
            data.extend([mapping(preprocess(tokenType, tokenVal)) for tokenType, tokenVal, _, _, _ in tokens
                             if tokenType != tokenize.COMMENT and
                             not tokenVal.startswith("'''") and
                             not tokenVal.startswith('"""')])
        except:
            print("Error when tokenizing %s: %s" % (filename, sys.exc_info()[0]))

    return data


def preprocess(tokentype, tokenval):
    if tokentype == tokenize.NUMBER:
        return number_token

    return tokenval


def build_vocab(data, oov_prob, oov_threshold):
    counter = collections.Counter(data)
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    print("%d words pre-filtering" % len(count_pairs))
    # remove words that occur once with probability oov_prob, effectively making them OOV
    count_pairs = [p for p in count_pairs if p[1] > oov_threshold or random.random() < oov_prob]
    print("%d words post-filtering" % len(count_pairs))

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(1, len(words) + 1)))
    word_to_id["§OOV§"] = 0
    return word_to_id


def get_data(path, listfile, seq_length, word_to_id):
    all_data = read_data(path, listfile, word_to_id)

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



