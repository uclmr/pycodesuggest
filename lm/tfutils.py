import collections
import six
import tensorflow as tf


def _is_sequence(seq):
    return (isinstance(seq, collections.Sequence) and
            not isinstance(seq, six.string_types))


def _yield_unpacked_state(state):
    for s in state:
        if _is_sequence(s):
            for si in _yield_unpacked_state(s):
                yield si
        else:
            yield s


def unpacked_state(state):
    if not _is_sequence(state):
        raise TypeError("state must be a sequence")
    return list(_yield_unpacked_state(state))


def _sequence_like(instance, args):
    try:
        assert isinstance(instance, tuple)
        assert isinstance(instance._fields, collections.Sequence)
        assert all(isinstance(f, six.string_types) for f in instance._fields)
        # This is a namedtuple
        return type(instance)(*args)
    except (AssertionError, AttributeError):
        # Not a namedtuple
        return type(instance)(args)


def _packed_state_with_indices(structure, flat, index):
    packed = []
    for s in structure:
        if _is_sequence(s):
            new_index, child = _packed_state_with_indices(s, flat, index)
            packed.append(_sequence_like(s, child))
            index = new_index
        else:
            packed.append(flat[index])
            index += 1
    return index, packed


def packed_state(structure, state):
    if not _is_sequence(structure):
        raise TypeError("structure must be a sequence")
    if not _is_sequence(state):
        raise TypeError("state must be a sequence")

    flat_structure = unpacked_state(structure)
    if len(flat_structure) != len(state):
        raise ValueError(
            "Internal error: Could not pack state.  Structure had %d elements, but "
            "state had %d elements.  Structure: %s, state: %s."
            % (len(flat_structure), len(state), structure, state))

    (_, packed) = _packed_state_with_indices(structure, state, 0)
    return _sequence_like(structure, packed)


def shift_tensor(t):
    """
    Shift a tensor along its first dimension
    """

    shape = tf.shape(t)
    left_start = tf.concat(0, [[1], tf.zeros([tf.shape(shape)[0]-1], tf.int32)])
    left_shape = tf.concat(0, [[shape[0]-1], shape[1:]])
    zeros = tf.concat(0, [[1], shape[1:]])
    t = tf.slice(t, left_start, left_shape)
    t = tf.concat(0, [t, tf.zeros(zeros, tf.float32)])
    return t


def replace_matrix_row(matrix, index, row_vector, row_size=None):
    """
    Replace the row index in matrix with row_vector
    """

    row_size = row_size or tf.shape(matrix)[0]

    def shift_and_append():
        left = tf.slice(matrix, [1, 0], [-1, -1])
        return tf.concat(0, [left, tf.expand_dims(row_vector, 0)])

    def replace():
        left = tf.slice(matrix, [0, 0], [index, -1])
        right = tf.slice(matrix, [index + 1, 0], [row_size - index - 1, -1])
        return tf.concat(0, [left, tf.expand_dims(row_vector, 0), right])

    return tf.cond(index >= row_size,
                   shift_and_append,
                   replace)

'''
def process(acc, current):
    count = tf.cast(current[0], tf.int32)
    current = tf.slice(current, [1], [-1])
    max = tf.shape(current)[0]
    sm = tf.expand_dims(tf.slice(current, [max - count], [-1]), 0)
    sm = tf.nn.softmax(sm)
    return tf.concat(0, [tf.zeros([max-count]), tf.squeeze(sm, [0])])


def jagged_softmax(input, counts, max):
    counts = tf.cast(counts, tf.float32)
    inputs = tf.concat(1, [counts, input])
    output = tf.scan(process, inputs, tf.zeros([0]), back_prop=False)
    return output
'''


def jagged_softmax(input, counts, max):
    max_iter = tf.shape(counts)[0]
    counts = tf.reshape(counts, [-1])

    def process(i, acc):
        count = tf.squeeze(tf.cast(tf.slice(counts, [i], [1]), tf.int32))
        current = tf.gather(input, i)
        sm = tf.expand_dims(tf.slice(current, [max - count], [-1]), 0)
        sm = tf.nn.softmax(sm)
        output = tf.concat(0, [tf.zeros([max-count]), tf.squeeze(sm, [0])])
        return [tf.add(i, tf.constant(1)),
            tf.concat(0, [acc, output])]

    def condition(i, _):
        return i < max_iter

    result = tf.while_loop(condition, process, [tf.constant(0), tf.zeros([0])])
    return tf.reshape(result[1], [-1, max])


'''
def jagged_softmax(input, mask, min):
    masked = tf.select(mask, input, min)
    sm = tf.nn.softmax(masked)
    return sm
'''