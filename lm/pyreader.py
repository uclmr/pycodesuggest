import tokenize
import os
import collections
import numpy as np
from glob import glob


# Reads and tokensises all python files in the given path
def _read_data(path):
    python_files = [y for x in os.walk(path) for y in glob(os.path.join(x[0], '*.py'))]

    tokens = []
    for filename in python_files[:25]:
        f = open(filename)
        tokens.extend(tokenize.generate_tokens(f.readline))

    return [tokenVal for tokenType, tokenVal, _, _, _ in tokens
            if tokenType != tokenize.COMMENT]


def _build_vocab(data):
    counter = collections.Counter(data)
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(len(words))))

    return word_to_id


def get_data(path, seq_length, char_level=0, train_proportion=0.6, valid_proportion=0.2):
    raw_data = _read_data(path)
    if char_level == 1:
        raw_data = [char for token in raw_data for char in list(token)]

    word_to_id = _build_vocab(raw_data)
    all_data = [word_to_id[word] for word in raw_data]
    vocab = set(all_data)
    vocab_size = len(vocab)

    num_sequences = len(all_data) // seq_length
    input_data = np.zeros([num_sequences, seq_length])
    targets = np.zeros([num_sequences, seq_length])

    for i in range(0, num_sequences-1):
        x = all_data[i*seq_length:(i+1)*seq_length]
        y = all_data[i*seq_length+1:(i+1)*seq_length+1]
        input_data[i,:] = x
        targets[i,:] = y

    train_split = int(len(input_data)*train_proportion)
    valid_split = int(train_split + len(input_data)*valid_proportion)

    train_data = np.array([input_data[:train_split], targets[:train_split]])
    valid_data = np.array([input_data[train_split+1:valid_split], targets[train_split+1:valid_split]])
    test_data = np.array([input_data[valid_split+1:], targets[valid_split+1:]])

    return train_data, valid_data, test_data, vocab_size, word_to_id

