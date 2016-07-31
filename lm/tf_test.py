import tensorflow as tf
import numpy as np

import tfutils


def test1():
    batch_size = 2
    seq_length = 3
    vocab_size = 10
    size = 5
    k = 6

    input_data = tf.placeholder(tf.int64, [batch_size, seq_length], name="inputs")
    targets = tf.placeholder(tf.int64, [batch_size, seq_length], name="targets")
    actual_lengths = tf.placeholder(tf.int64, [batch_size], name="actual_lengths")
    is_var_placeholder = tf.placeholder(tf.bool, [batch_size, seq_length], name="is_var")
    is_var = tf.tile(tf.reshape(is_var_placeholder, [batch_size, seq_length, 1]), [1, 1, size])

    embedding = tf.get_variable("embedding", [vocab_size, size])
    inputs = tf.gather(embedding, input_data)

    cell = tf.nn.rnn_cell.BasicLSTMCell(size, forget_bias=1.0, state_is_tuple=True)
    initial_state = cell.zero_state(batch_size, tf.float32)

    outputs = []
    state = initial_state
    for step in range(seq_length):
        if step > 0:
            tf.get_variable_scope().reuse_variables()
        (cell_output, state) = cell(inputs[:, step, :], state)

        var_attention = tf.cond()

        outputs.append(cell_output)

    output = tf.pack(outputs)
    output = tf.reshape(output, [-1, size])
    softmax_w = tf.get_variable("softmax_w", [size, vocab_size])
    softmax_b = tf.get_variable("softmax_b", [vocab_size])
    logits = tf.matmul(output, softmax_w) + softmax_b
    predict = tf.nn.softmax(logits)


def test2():
    batch_size = 2
    seq_length = 4
    vocab_size = 10
    size = 5
    k = 2

    input_placeholder = tf.placeholder(tf.int64, [batch_size, seq_length], name="inputs")
    is_var_placeholder = tf.placeholder(tf.float32, [batch_size, seq_length], name="is_var")

    embedding = tf.get_variable("embedding", [vocab_size, size])
    inputs = tf.gather(embedding, input_placeholder)
    is_var = tf.tile(tf.reshape(is_var_placeholder, [batch_size, seq_length, 1]), [1, 1, size])

    V = tf.zeros([k, batch_size, size])
    V_index = tf.constant(0)

    with tf.Session() as sess:
        input_data = np.array([[1, 2, 2, 3], [4, 5, 3, 6]])
        var_indices_data = np.array([[0, 1, 0, 1], [1, 0, 0, 1]])
        print(var_indices_data)
        init = tf.initialize_all_variables()
        sess.run(init)
        input_out, is_var_out = sess.run([inputs, is_var], feed_dict={
            input_placeholder: input_data,
            is_var_placeholder: var_indices_data
        })

        print("Input:")
        print(input_out)
        print("Is var:")
        print(is_var_out)

        def shift_v(V):
            V = tf.slice(V, [1, 0, 0], [k - 1, batch_size, size])
            V = tf.concat(0, [V, tf.zeros([1, batch_size, size])])
            return V

        def add_to_v(V, step_input, step_is_var, v_index):
            V, v_index = tf.cond(v_index >= tf.shape(V)[0],
                                 lambda: (shift_v(V), v_index - 1),
                                 lambda: (V, v_index))
            adding = tf.reshape(tf.mul(step_input, step_is_var), [1, batch_size, size])
            left = tf.slice(V, [0, 0, 0], [v_index, batch_size, size])
            right = tf.slice(V, [v_index + 1, 0, 0], [k - v_index - 1, batch_size, size])
            return tf.concat(0, [left, adding, right]), v_index + 1

        for step in range(seq_length):
            step_input = inputs[:, step, :]
            step_is_var = is_var[:, step, :]

            V, V_index = tf.cond(tf.equal(tf.reduce_max(tf.abs(step_is_var)), tf.constant(0.0)),
                                 lambda: (V, V_index),
                                 lambda: add_to_v(V, step_input, step_is_var, V_index)
                                 )

            step_out, var_out, V_out, V_index_out = sess.run([step_input, step_is_var, V, V_index], feed_dict={
                input_placeholder: input_data,
                is_var_placeholder: var_indices_data
            })
            print("Step: ")
            print(step)
            print("Input: ")
            print(step_out)
            print("Variable mask: ")
            print(var_out)
            print("V: ")
            print(V_out)
            print("V_Index: ")
            print(V_index_out)


def test5():
    batch_size = 2
    seq_length = 4
    vocab_size = 10
    size = 5
    k = 3

    input_placeholder = tf.placeholder(tf.int64, [batch_size, seq_length], name="inputs")
    is_var_placeholder = tf.placeholder(tf.float32, [batch_size, seq_length], name="is_var")

    embedding = tf.get_variable("embedding", [vocab_size, size])
    inputs = tf.gather(embedding, input_placeholder)
    is_var = tf.tile(tf.reshape(is_var_placeholder, [batch_size, seq_length, 1]), [1, 1, size])

    V = tf.zeros([batch_size, k, size])
    V_index = tf.zeros(0, [batch_size])

    with tf.Session() as sess:
        input_data = np.array([[1, 2, 2, 3], [4, 5, 3, 6]])
        var_indices_data = np.array([[0, 1, 0, 1], [1, 0, 0, 1]])
        print(var_indices_data)
        init = tf.initialize_all_variables()
        sess.run(init)
        input_out, is_var_out = sess.run([inputs, is_var], feed_dict={
            input_placeholder: input_data,
            is_var_placeholder: var_indices_data
        })

        print("Input:")
        print(input_out)
        print("Is var:")
        print(is_var_out)

        def shift_v(V):
            V = tf.slice(V, [1, 0, 0], [k - 1, batch_size, size])
            V = tf.concat(0, [V, tf.zeros([1, batch_size, size])])
            return V

        def add_to_v(V, step_input, step_is_var, v_index):
            V, v_index = tf.cond(v_index >= tf.shape(V)[0],
                                 lambda: (shift_v(V), v_index - 1),
                                 lambda: (V, v_index))
            adding = tf.reshape(tf.mul(step_input, step_is_var), [1, batch_size, size])
            left = tf.slice(V, [0, 0, 0], [v_index, batch_size, size])
            right = tf.slice(V, [v_index + 1, 0, 0], [k - v_index - 1, batch_size, size])
            return tf.concat(0, [left, adding, right]), v_index + 1

        for step in range(seq_length):
            step_input = inputs[:, step, :]
            step_is_var = is_var[:, step, :]

            V, V_index = tf.cond(tf.equal(tf.reduce_max(tf.abs(step_is_var)), tf.constant(0.0)),
                                 lambda: (V, V_index),
                                 lambda: add_to_v(V, step_input, step_is_var, V_index)
                                 )

            step_out, var_out, V_out, V_index_out = sess.run([step_input, step_is_var, V, V_index], feed_dict={
                input_placeholder: input_data,
                is_var_placeholder: var_indices_data
            })
            print("Step: ")
            print(step)
            print("Input: ")
            print(step_out)
            print("Variable mask: ")
            print(var_out)
            print("V: ")
            print(V_out)
            print("V_Index: ")
            print(V_index_out)


def test3():
    batch_size = 3
    seq_length = 4
    vocab_size = 10
    size = 5
    k = 2

    v = tf.random_normal([k, batch_size, size])
    v_trans = tf.transpose(v, [1, 0, 2])
    w_v = tf.random_normal([k, size])
    mul = w_v * v_trans

    with tf.Session() as sess:
        v_out, v_trans_out, w_v_out, mul_out = sess.run([v, v_trans, w_v, mul])
        print("v:\n %s" % v_out)
        print("v_trans:\n %s" % v_trans_out)
        print("w_v:\n %s" % w_v_out)
        print("mul:\n %s" % mul_out)


def test4():
    batch = 2
    k = 3
    size = 4

    # Make these tensors "global", since they are constants
    compare = tf.tile(tf.constant([k]), [2])
    max_indices = tf.tile(tf.constant([k - 1]), [batch])

    with tf.Session() as sess:
        c = tf.constant([[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
                         [[13, 14, 15, 16], [0, 0, 0, 0], [0, 0, 0, 0]]], tf.float32)
        step_input = tf.constant([[17, 18, 19, 20], [21, 22, 23, 24]], tf.float32)
        step_mask = tf.constant([False, True])

        # c_shifted = tf.transpose(tfutils.shift_tensor(tf.transpose(c, [1, 0, 2])), [1, 0, 2])

        indices = tf.constant([3, 1])

        # predicate = tf.logical_and(indices >= compare, step_mask)
        # t = tf.select(predicate, c_shifted, c)
        # indices = tf.select(predicate, max_indices, indices)

        t_unpacked = tf.unpack(c)

        for i in range(batch):
            #t_unpacked[i] = tf.cond(step_mask[i],
            #                        lambda: tfutils.replace_matrix_row2(
            #                            t_unpacked[i], indices[i], step_input[i, :], k, size),
            #                        lambda: t_unpacked[i])
            t_unpacked[i] = tfutils.replace_matrix_row(t_unpacked[i], indices[i], step_input[i, :], k)

        t = tf.pack(t_unpacked)
        indices = tf.select(step_mask, indices+1, indices)
        t = tf.select(step_mask, t, c)
        with tf.variable_scope("my_scope"):
            myvar = tf.get_variable("myvar", [1,1])


        print("Updated indices: %s\n" % indices.eval())
        print("C: %s\n" % c.eval())
        print("T: %s\n" % t.eval())


def test5():
    with tf.name_scope('aa'):
        with tf.variable_scope('bb'):
            x = tf.get_variable(
                'biases', (2,),
                initializer=tf.constant_initializer()
            )
            y1 = tf.identity(x, name='bb')
            print(y1.name)
        with tf.variable_scope('cc'):
            x = tf.get_variable(
                'biases', (2,),
                initializer=tf.constant_initializer()
            )
            y2 = tf.identity(x, name='cc')
            print(y2.name)


def test6():
    num_inputs = 10
    num_weeks = 5
    num_classes = 2
    state_size = 50

    sess = tf.InteractiveSession()

    #Inputs
    x = tf.placeholder(tf.float32, [None, num_inputs])

    #Special RNN TF Input Shape
    x_ = tf.reshape(x, [1, num_weeks, num_inputs])

    #Define the labels
    y_ = tf.placeholder(tf.float32, [None, num_classes])

    #Define RNN Cell
    #RNN's method for looking back in time.
    cell = tf.nn.rnn_cell.BasicRNNCell(state_size)
    #Intelligently handles recursion instead of unrolling full computation.
    outputs, states = tf.nn.dynamic_rnn(cell, x_, dtype = tf.float32, initial_state = None)

    #Define Weights and Biases
    W1 = tf.Variable(tf.truncated_normal([state_size, num_classes], stddev =1.0 / np.sqrt(num_inputs)))
    b1 = tf.Variable(tf.constant(0.1, shape = [num_classes]))

    #reshape output for normal usage
    h1 = tf.reshape(outputs, [-1, state_size])

    #softmax output, remember, its a classifier
    y = tf.nn.softmax(tf.matmul(h1, W1) + b1)

if __name__ == "__main__":
    test6()
