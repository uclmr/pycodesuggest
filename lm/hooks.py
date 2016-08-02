from tfrnn.hooks import TraceHook, Hook
from Trainer import iterate_batch, get_evals, get_initial_state, construct_feed_dict, extract_results
import tensorflow as tf
import numpy as np
import sys

from utils import attention_masks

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
    def __init__(self, model, map, attns, at_every_epoch=1, sample_length=20):
        if model.seq_length != 1 or model.batch_size != 1:
            raise ValueError("Generator Hook only works with a model with a batch size and sequence length of 1")

        self.model = model
        self.attns = attns
        self.at_every_epoch = at_every_epoch
        self.prediction_op = tf.argmax(model.predict, 1)
        self.sample_length = sample_length
        self.map = map
        self.inverse_map = {v: k for k, v in map.items()}
        self.test_cases = [["class"], ["def"], ["for"], ["if"]]

    def __call__(self, sess, epoch, iteration, model, loss, _):
        if iteration == 0 and epoch % self.at_every_epoch == 0:
            print("Generating %d samples from model" % len(self.test_cases))
            evals = get_evals([self.prediction_op], self.model)
            for testcase in self.test_cases:
                output = list(testcase)
                state, att_states, att_counts = get_initial_state(self.model)

                for i in range(len(testcase) + self.sample_length):
                    # TODO: Need to determine whether a generated token is a variable?
                    # Run it through the parser?
                    att_mask = attention_masks(self.attns, [0], 1)
                    data = (np.array([[self.map[output[i]]]]), np.array([[1]]), np.array([att_mask]), np.array([1]))
                    feed_dict = construct_feed_dict(self.model, data, state, att_states, att_counts)

                    results = sess.run(evals, feed_dict)
                    results, state, att_states, att_counts, _, _ = extract_results(results, evals, 1, self.model)

                    output_token = self.inverse_map[results[0][0]]

                    if i >= len(testcase)-1:
                        output.append(output_token)

                print(" ".join(output))


class TopKAccuracyHook(TraceHook):
    def __init__(self, summary_writer, model, batcher, ks, at_every_epoch=1):
        super(TopKAccuracyHook, self).__init__(summary_writer)
        self.ks = ks
        self.mask = tf.sign(tf.abs(model.targets))
        self.mask = tf.reshape(self.mask, [-1])
        self.at_every_epoch = at_every_epoch
        self.batcher = batcher
        self.model = model
        shaped_targets = tf.reshape(model.targets, [model.config.batch_size * model.config.seq_length])

        self.top_k_ops = [tf.reduce_sum(tf.cast(tf.nn.in_top_k(model.predict, shaped_targets, k), tf.int64)*self.mask)
                          for k in ks]

    def __call__(self, sess, epoch, iteration, model, _, __):
        if iteration == 0 and epoch % self.at_every_epoch == 0:
            accuracy_vals = {}
            total = 0.0
            for k in self.ks:
                accuracy_vals[k] = 0.0

            def iter_hook(results, actual_lengths):
                nonlocal total
                total += sum(actual_lengths)
                for i, k in enumerate(self.ks):
                    accuracy_vals[k] += results[i]

            iterate_batch(self.top_k_ops, self.model, self.batcher, sess, iter_hook)

            for k in self.ks:
                tag = "Top_" + str(k) + "_accuracy"
                summary_tag = tag + (self.batcher.description or "")
                self.update_summary(sess, epoch, summary_tag, accuracy_vals[k]/total)

                print("Epoch " + str(epoch) + "\t" + (self.batcher.description or "") +
                      "\t " + tag + ": " + str(accuracy_vals[k]/total))

            sys.stdout.flush()
