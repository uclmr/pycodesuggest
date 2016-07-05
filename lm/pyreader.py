import tokenize
import os
import collections
import numpy as np
import sys
import random
import itertools
import math

pad_token, pad_id = "§PAD§", 0
oov_token, oov_id = "§OOV§", 1
number_token = "§NUM§"


class Container:
    def __init__(self, inputs, targets, actual_lengths):
        self.inputs = inputs
        self.targets = targets
        self.actual_lengths = actual_lengths
        self.num_sequences = len(inputs)


# Reads and tokensises all python files in the given path
def read_data(path, listfile, word_to_id=None):
    with open(listfile) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    mapping = (lambda x: x) if word_to_id is None else (lambda x: word_to_id.get(x, oov_id))

    data = []
    for filename in python_files:
        try:
            with tokenize.open(filename) as f:
                tokens = tokenize.generate_tokens(f.readline)
                data.append([mapping(preprocess(tokenType, tokenVal)) for tokenType, tokenVal, _, _, _ in tokens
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
    counter = collections.Counter(list(itertools.chain(*data)))
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    print("%d words pre-filtering" % len(count_pairs))
    # remove words that occur once with probability oov_prob, effectively making them OOV
    count_pairs = [p for p in count_pairs if p[1] > oov_threshold or random.random() > oov_prob]
    print("%d words post-filtering" % len(count_pairs))

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(2, len(words) + 2)))
    word_to_id[oov_token] = oov_id
    word_to_id[pad_token] = pad_id
    return word_to_id


def get_data(path, listfile, seq_length, word_to_id):
    all_data = read_data(path, listfile, word_to_id)
    data = []
    for filedata in all_data:
        num_sequences = math.ceil(len(filedata) / seq_length)
        input_data = np.zeros([num_sequences, seq_length]).astype("int64")
        targets = np.zeros([num_sequences, seq_length]).astype("int64")
        actual_lengths = []

        for i in range(num_sequences):
            x = filedata[i * seq_length:(i + 1) * seq_length]
            y = filedata[i * seq_length + 1:(i + 1) * seq_length + 1]
            actual_length_x = len(x)
            actual_length_y = len(y)
            input_data[i, :actual_length_x] = x
            targets[i, :actual_length_y] = y
            actual_lengths.append(actual_length_x)

        container = Container(input_data, targets, actual_lengths)
        data.append(container)

    return data


# Partition data based on the sequence lengths:
'''def partition_data(data, num_partitions):
    def split(a, n):
        k, m = len(a) // n, len(a) % n
        return (a[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n))

    max_seqs = max(data, key=lambda c: c.num_sequences).num_sequences
    min_seqs = min(data, key=lambda c: c.num_sequences).num_sequences
    buckets = dict([(s, []) for s in split(range(min_seqs, max_seqs+1), num_partitions)])
    print(buckets)
    keys = buckets.keys()
    for datum in data:
        for key in keys:
            if datum.num_sequences in key:
                buckets[key].append(datum)
                break

    return buckets
'''


def partition_data(data, num_partitions):
    total_sequences = sum([c.num_sequences for c in data])
    bucket_size = total_sequences // num_partitions
    data = sorted(data, key=lambda c: c.num_sequences)
    buckets = {}
    counter = 0
    for i in range(num_partitions):
        bucket = []
        assigned_sequences = 0
        while assigned_sequences < bucket_size and counter < len(data):
            bucket.append(data[counter])
            assigned_sequences += data[counter].num_sequences
            counter += 1
        buckets[i] = bucket

    return buckets


if __name__ == "__main__":
    path = "/Users/avishkar/pythonRepos"
    listfile = "/Users/avishkar/pythonRepos/valid_files.txt"
    raw_data = read_data(path, listfile)
    word_to_id = build_vocab(raw_data, 1, 1)
    data = get_data(path, listfile, 20, word_to_id)
    print("Number of files: %d, Number of sequences in first file: %d" % (len(data), data[0].num_sequences))
    buckets = partition_data(data, 2)
    print("Bucket sizes:")
    print([(k, len(buckets[k])) for k in buckets])

