import os
import sys
import shutil
import copy
from glob import iglob

import itertools

import numpy as np

from model import AttentionModel, BasicModel
from model import AttentionOverOutputModel


def get_file_list(config, data_path, pattern, description):
    files = [y for x in os.walk(data_path) for y in iglob(os.path.join(x[0], pattern))]

    if len(files) == 0:
        print("No partitions found for %s data, exiting..." % description)
        sys.exit()

    print("Found %d%s partitions for %s data"
          % (len(files), " prebatched" if config.use_prebatched else "", description))
    if config.num_partitions:
        print("But only using %d due to num_partitions parameter" % config.num_partitions)
    files = files[:config.num_partitions]
    return files


def copy_temp_files(files, temp_dir):
    temp_files = []
    for file in files:
        target_file = os.path.split(file)[1]
        target_file = os.path.join(temp_dir, target_file)
        shutil.copy2(file, target_file)
        temp_files.append(target_file)
    return temp_files


def create_model(config, is_training):
    if (config.attention and not config.attention_variant) \
            or (config.attention and config.attention_variant not in ["input", "output"]):
        raise ValueError("Must specify a valid value for attention_variant when attention flag is set")

    if config.attention and config.attention_variant == "input":
        return AttentionModel(is_training=is_training, config=config)
    elif config.attention and config.attention_variant == "output":
        return AttentionOverOutputModel(is_training=is_training, config=config)
    else:
        return BasicModel(is_training=is_training, config=config)


def attention_masks(attns, var_flags, length):
    lst = []
    if "full" in attns:
        lst.append(np.ones([1, length]))
    if "identifiers" in attns:
        # lst.append(np.array([container.var_flags[seq][0:length]]))
        lst.append(np.array([var_flags[0:length]]))

    return np.transpose(np.concatenate(lst)) if lst else np.zeros([length, 0])


class FlagWrapper:
    def __init__(self, dictionary):
        self.__dict__ = dictionary

    def __getattr__(self, name):
        return self.__dict__['__flags'][name]


def copy_flags(flags):
    dict_copy = copy.copy(flags.__dict__)
    return FlagWrapper(dict_copy)


def identity_map(x):
    return x


def flatmap(func, *iterable):
    return itertools.chain.from_iterable(map(func, *iterable))
