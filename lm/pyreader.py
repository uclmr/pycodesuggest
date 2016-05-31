import tokenize
import os
import collections
import numpy as np
import sys


# Reads and tokensises all python files in the given path
def _read_data(path, listfile):
    with open(listfile) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    tokens = []
    for filename in python_files:
        try:
            f = open(filename)
            tokens.extend(tokenize.generate_tokens(f.readline))
        except:
            print("Error when tokenizing %s: %s" % (filename, sys.exc_info()[0]))

    return [tokenVal for tokenType, tokenVal, _, _, _ in tokens
            if tokenType != tokenize.COMMENT]


def _build_vocab(data):
    counter = collections.Counter(data)
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(len(words))))

    return word_to_id


def get_data(path, listfile, seq_length, word_to_id=None, char_level=0):
    raw_data = _read_data(path, listfile)
    if char_level == 1:
        raw_data = [char for token in raw_data for char in list(token)]

    if word_to_id is None:
        word_to_id = _build_vocab(raw_data)

    all_data = [word_to_id.get(word, 0) for word in raw_data]

    num_sequences = len(all_data) // seq_length
    input_data = np.zeros([num_sequences, seq_length])
    targets = np.zeros([num_sequences, seq_length])

    for i in range(0, num_sequences-1):
        x = all_data[i*seq_length:(i+1)*seq_length]
        y = all_data[i*seq_length+1:(i+1)*seq_length+1]
        input_data[i, :] = x
        targets[i, :] = y

    data = np.array([input_data, targets])
    return data, word_to_id

