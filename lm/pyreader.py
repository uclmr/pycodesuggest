import tokenize
import os
import collections
import numpy as np
from glob import glob


# Reads and tokensises all python files in the given path
def _read_data(path):
    python_files = [y for x in os.walk(path) for y in glob(os.path.join(x[0], '*.py'))]

    tokens = []
    for filename in python_files:
        f = open(filename)
        tokens.extend(tokenize.generate_tokens(f.readline))

    return [tokenVal for tokenType, tokenVal, _, _, _ in tokens if tokenType != tokenize.COMMENT]


def _build_vocab(data):
    counter = collections.Counter(data)
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(len(words))))

    return word_to_id


def get_data(path):
    train_proportion = 0.6
    valid_proportion = 0.2

    data = _read_data(path)

    word_to_id = _build_vocab(data)
    all_data = [word_to_id[word] for word in data]

    train_split = int(len(all_data)*train_proportion)
    valid_split = int(train_split + len(all_data)*valid_proportion)

    train_data = all_data[:train_split]
    valid_data = all_data[train_split+1:valid_split]
    test_data = all_data[valid_split+1:]

    vocab_length = len(word_to_id)
    return train_data, valid_data, test_data, vocab_length


def token_iterator(raw_data, batch_size, num_steps):
    raw_data = np.array(raw_data, dtype=np.int32)

    data_len = len(raw_data)
    batch_len = data_len // batch_size
    data = np.zeros([batch_size, batch_len], dtype=np.int32)
    for i in range(batch_size):
        data[i] = raw_data[batch_len * i:batch_len * (i + 1)]

    epoch_size = (batch_len - 1) // num_steps

    if epoch_size == 0:
        raise ValueError("epoch_size == 0, decrease batch_size or num_steps")

    for i in range(epoch_size):
        x = data[:, i*num_steps:(i+1)*num_steps]
        y = data[:, i*num_steps+1:(i+1)*num_steps+1]
        yield (x, y)


