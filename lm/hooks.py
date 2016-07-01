from tfrnn.hooks import TraceHook, Hook
from Trainer import iterate_batch
import tensorflow as tf
import numpy as np
import sys

PERPLEXITY_TRACE_TAG = "Perplexity"


class PerplexityHook(TraceHook):
    def __init__(self, summary_writer, model, batcher, at_every_epoch=1):
        super(PerplexityHook, self).__init__(summary_writer)
        self.cross_entropy = tf.nn.sparse_softmax_cross_entropy_with_logits(
            model.logits, tf.reshape(model.targets, [-1]))
        self.mask = tf.sign(tf.abs(model.targets))
        self.mask = tf.cast(tf.reshape(self.mask, [-1]), tf.float32)
        self.cross_entropy *= self.mask  # Zero out entries where the target is 0 (padding)
        self.cost_op = tf.reduce_sum(self.cross_entropy)
        self.batcher = batcher
        self.at_every_epoch = at_every_epoch
        self.model = model

    def __call__(self, sess, epoch, iteration, _, __, ___):
        if iteration == 0 and epoch % self.at_every_epoch == 0:
            vals = {"cost": 0.0, "iters": 0.0}

            def iter_hook(results, actual_lengths):
                vals["cost"] += results[0]
                vals["iters"] += sum(actual_lengths)

            evals = [self.cost_op, self.cross_entropy, self.mask]
            iterate_batch(evals, self.model, self.batcher, sess, iter_hook)

            perplexity = np.exp(vals["cost"] / vals["iters"])
            self.update_summary(sess, epoch, PERPLEXITY_TRACE_TAG + (self.batcher.description or ""), perplexity)

            print("Epoch " + str(epoch) + "\t" + (self.batcher.description or "") +
                  "\tPerplexity " + str(perplexity))

            sys.stdout.flush()


# Pass the qualitative test set in to prime the samples
class GeneratorHook(Hook):
    def __init__(self, model, map, at_every_epoch=1, sample_length=20):
        self.model = model
        self.at_every_epoch = at_every_epoch
        self.prediction_op = tf.argmax(model.predict, 1)
        self.sample_length = sample_length
        self.map = map
        self.inverse_map = {v: k for k, v in map.items()}
        self.test_cases = [["class"], ["def"], ["for"], ["if"]]

    def __call__(self, sess, epoch, iteration, model, loss, _):
        if iteration == 0 and epoch % self.at_every_epoch == 0:
            print("Generating %d samples from model" % len(self.test_cases))
            for testcase in self.test_cases:
                output = list(testcase)
                state = []
                for c, m in self.model.initial_state:
                    state.append((c.eval(), m.eval()))

                evals = [self.prediction_op]
                for c, m in self.model.final_state:
                    evals.append(c)
                    evals.append(m)

                for i in range(len(testcase) + self.sample_length):
                    feed_dict = {
                        self.model.input_data: np.array([[self.map[output[i]]]]),
                        self.model.actual_lengths: np.array([1])
                    }
                    for j, (c, m) in enumerate(self.model.initial_state):
                        feed_dict[c], feed_dict[m] = state[j]

                    results = sess.run(evals, feed_dict)

                    output_token = self.inverse_map[results[0][0]]
                    state_flat = results[1:]    # [c1, m1, c2, m2]
                    state = [state_flat[i:i+2] for i in range(0, len(state_flat), 2)]

                    if i >= len(testcase)-1:
                        output.append(output_token)

                print(" ".join(output))
