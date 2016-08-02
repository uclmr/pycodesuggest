import tensorflow as tf
import numpy as np

import tfutils


def test1():
    sess = tf.Session()
    k = 3
    batch = 4
    counts = tf.constant([1, 3, 2, 0])
    alpha = tf.constant([[0.0, 0.0, 1.0], [0, 5, -2], [0, 9, -9], [0, 0, 0]])
    alphas = tf.unpack(alpha)
    for i in range(batch):
        current = alphas[i]
        sm = tf.expand_dims(tf.slice(current, [k - counts[i]], [-1]), 0)
        print("%d : %s" % (i, sm.eval(session=sess)))
        sm = tf.nn.softmax(sm)
        print(sm.eval(session=sess))
        print(tf.zeros([k - counts[i]]).eval(session=sess))
        alphas[i] = tf.concat(0, [tf.zeros([k - counts[i]]), tf.squeeze(sm, [0])])
        print(alphas[i].eval(session=sess))

    alpha2 = tf.pack(alphas)

    print(alpha.eval(session=sess))
    print(alpha2.eval(session=sess))


def test2():
    with tf.Session() as sess:
        k = 2
        batch = 3
        size = 4

        input = tf.constant([[[1, 2, 3, 4], [5, 6, 7, 8]],
                             [[13, 14, 15, 16], [17, 18, 19, 20]],
                             [[25, 26, 27, 28], [29, 30, 31, 32]]])

        state = tf.constant([[1.1, 2.2, 3.3, 4.4],
                             [5.5, 6.6, 7.7, 8.8],
                             [9.9, 10.10, 11.11, 12.12]])

        print(input.eval())
        print(state.eval())

        shaped_input = tf.reshape(input, [-1, size])
        print(shaped_input.eval())

        state_tiled = tf.reshape(tf.tile(state, [1, k]), [-1, size])
        print(state_tiled.eval())


def test3():
    with tf.Session() as sess:
        k = 3
        batch = 4
        counts = tf.constant([[1], [3], [2], [4]])
        alpha = tf.constant([[0.0, 0.0, 1.0], [0, 5, -2], [0, 9, -9], [0, 0, 0]])
        print(alpha.eval())
        print(tf.minimum(counts, k).eval())
        alpha = tfutils.jagged_softmax(alpha, counts, k)
        print(alpha.eval())

if __name__ == "__main__":
    test3()
