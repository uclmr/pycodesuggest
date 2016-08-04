import tokenize
import os
import collections
from io import StringIO

import numpy as np
import sys
import itertools
import math

import astwalker
from normalisation import get_source_tree

pad_token, pad_id = "§PAD§", 0
oov_token, oov_id = "§OOV§", 1
indent_token = "§<indent>§"
dedent_token = "§<dedent>§"
number_token = "§NUM§"


class Container:
    def __init__(self, inputs, targets, actual_lengths, masks):
        self.inputs = inputs
        self.targets = targets
        self.actual_lengths = actual_lengths
        self.num_sequences = len(inputs)
        self.masks = masks


# Reads and tokensises all python files in the given path
def read_data(path, listfile, word_to_id=None, gen_def_positions=True):
    if isinstance(listfile, list):
        python_files = [os.path.join(path, f) for f in listfile]
    else:
        with open(listfile) as f:
            python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    mapping = (lambda x: x) if word_to_id is None else (lambda x: word_to_id.get(x, oov_id))

    data = []
    definition_positions = []
    for filename in python_files:
        try:
            source, tree = get_source_tree(filename)
            tokens = tokenize.generate_tokens(StringIO(source).readline)

            data.append([(mapping(preprocess(tokenType, tokenVal)), start) for tokenType, tokenVal, start, _, _
                         in tokens
                         if tokenType != tokenize.COMMENT and
                         not tokenVal.startswith("'''") and
                         not tokenVal.startswith('"""') and
                         (tokenType == tokenize.DEDENT or tokenVal != "")])

            if gen_def_positions:
                walker = astwalker.ASTWalker()
                walker.walk(tree)
                definition_positions.append(walker.definition_positions)

        except:
            print("Error when tokenizing %s: %s" % (filename, sys.exc_info()[0]))

    return data, definition_positions


def preprocess(tokentype, tokenval):
    if tokentype == tokenize.NUMBER:
        return number_token

    elif tokentype == tokenize.INDENT:
        return indent_token

    elif tokentype == tokenize.DEDENT:
        return dedent_token

    return tokenval


def build_vocab(data, oov_threshold, force_include=None):
    force_include = force_include or []
    counter = collections.Counter(itertools.chain(itertools.chain(*data), force_include))
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])

    count_pairs = (p for p in count_pairs if p[1] > oov_threshold or p[0] in force_include)

    words, _ = list(zip(*count_pairs))
    word_to_id = dict(zip(words, range(2, len(words) + 2)))
    word_to_id[oov_token] = oov_id
    word_to_id[pad_token] = pad_id
    return word_to_id


def get_data(path, listfile, seq_length, word_to_id):
    all_data, def_positions = read_data(path, listfile, word_to_id)
    identifier_types = astwalker.possible_types()
    num_masks = len(identifier_types)
    def_positions = [[[t[1] for t in fp if t[0] == k] for k in identifier_types] for fp in def_positions]
    data = []

    # Prevent indent and dedent tokens from being flagged as variables, which can occur because dedent
    # in particular takes up no columns
    non_vars = [word_to_id[indent_token], word_to_id[dedent_token]]

    for j in range(len(all_data)):
        filedata = list(all_data[j])
        file_positions = def_positions[j]

        num_sequences = math.ceil(len(filedata) / seq_length)
        input_data = np.zeros([num_sequences, seq_length]).astype("int64")
        targets = np.zeros([num_sequences, seq_length]).astype("int64")
        masks_data = np.zeros([num_sequences, num_masks, seq_length]).astype("bool")
        actual_lengths = []

        for i in range(num_sequences):
            x = [t[0] for t in filedata[i * seq_length:(i + 1) * seq_length]]
            y = [t[0] for t in filedata[i * seq_length + 1:(i + 1) * seq_length + 1]]
            masks = [[t[1] in fp and t[0] not in non_vars for fp in file_positions]
                     for t in filedata[i * seq_length:(i + 1) * seq_length]]

            actual_length_x = len(x)
            actual_length_y = len(y)

            input_data[i, :actual_length_x] = x
            targets[i, :actual_length_y] = y
            masks_data[i, :, :actual_length_x] = np.transpose(masks)

            actual_lengths.append(actual_length_y)

        container = Container(input_data, targets, actual_lengths, masks_data)
        data.append(container)

    return data


def partition_data(data, num_partitions):
    total_sequences = sum(c.num_sequences for c in data)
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
    listfile = "/Users/avishkar/pythonRepos/debug_files.txt"
    raw_data, _ = read_data(path, listfile)
    raw_tokens = [[t[0] for t in file] for file in raw_data]
    word_to_id = build_vocab(raw_tokens, 1, 1)
    data = get_data(path, listfile, 20, word_to_id)
    print("Number of files: %d, Number of sequences in first file: %d" % (len(data), data[0].num_sequences))
    buckets = partition_data(data, 2)
    print("Bucket sizes:")
    print([(k, len(buckets[k])) for k in buckets])
