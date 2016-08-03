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

        input = tf.constant([[[1.0, 1, 1, 1], [1, 1, 1, 1]],
                             [[2, 2, 2, 2], [2, 2, 2, 2]],
                             [[3, 3, 3, 3], [3, 3, 3, 3]]])

        state = tf.constant([[1.1, 1.1, 1.1, 1.1],
                             [2.2, 2.2, 2.2, 2.2],
                             [3.3, 3.3, 3.3, 3.3]])

        w = tf.ones([size, 1])

        print("Input: %s" % input.eval())
        print("State: %s " % state.eval())
        print("w: %s" % w.eval())

        shaped_input = tf.reshape(input, [-1, size])
        print("Shaped input: %s" % shaped_input.eval())

        state_tiled = tf.reshape(tf.tile(state, [1, k]), [-1, size])
        print("Tiled state: %s" % state_tiled.eval())

        M = shaped_input + state_tiled
        print("M: %s " % M.eval())

        mul = tf.matmul(M, w)
        print("mul: %s" % mul.eval())

        final = tf.reshape(mul, [-1, k])
        print("final: %s" % final.eval())

def test3():
    with tf.Session() as sess:
        k = 3
        batch = 4
        counts = tf.constant([[1], [3], [2], [4]])
        counts = tf.minimum(counts, k)
        alpha = tf.constant([[0.0, 0.0, 1.0], [0, 5, -2], [0, 9, -9], [0, 0, 0]])
        print(alpha.eval())
        mask = tf.cast(tf.sign(tf.abs(alpha)), tf.bool)
        print(mask.eval())
        alpha2 = tf.select(mask, alpha, tf.ones([batch, k])*-100000000.0)
        print(alpha2.eval())
        sm = tf.nn.softmax(alpha2)
        print(sm.eval())

        alpha3 = tfutils.jagged_softmax(alpha, tf.ones([batch, k])*-100000000.0)
        print("Alpha3: %s" % alpha3.eval())


if __name__ == "__main__":
    test3()
