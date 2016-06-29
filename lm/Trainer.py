import tensorflow as tf
import numpy as np


def iterate_batch(evals, model, batcher, session, hook):
    num_evals = len(evals)
    for c, m in model.final_state:
        evals.append(c)
        evals.append(m)

    for batch in batcher:
        state = []
        for c, m in model.initial_state:
            state.append((c.eval(), m.eval()))

        for seq_batch in batcher.sequence_iterator(batch):

            feed_dict = {
                model.input_data: seq_batch[0],
                model.targets: seq_batch[1],
                model.actual_lengths: seq_batch[2]
            }

            for i, (c, m) in enumerate(model.initial_state):
                feed_dict[c], feed_dict[m] = state[i]

            results = session.run(evals, feed_dict=feed_dict)
            state_flat = results[num_evals:]    # [c1, m1, c2, m2]
            state = [state_flat[i:i+2] for i in range(0, len(state_flat), 2)]
            hook(results[0:num_evals], seq_batch[2])


class Trainer(object):

    """
    Object representing a TensorFlow trainer.
    """

    class Tracker:
        def __init__(self):
            self.total_loss = 0.0
            self.processed = 0.0
            self.iteration = 1

    def __init__(self, optimizer, max_epochs, hooks, model, minimization_op=None):
        self.loss = None
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.hooks = hooks
        self.minimization_op = minimization_op
        self.model = model

    def __call__(self, batcher, loss, session):
        self.loss = loss
        minimization_op = self.minimization_op or self.optimizer.minimize(loss)

        init = tf.initialize_all_variables()
        session.run(init)

        for hook in self.hooks:
            hook(session, 0, 0, self.model.logits, 0, 0)

        for epoch in range(1, self.max_epochs+1):
            epoch_tracker = Trainer.Tracker()

            def iter_hook(results, actual_lengths):
                current_loss = sum(results[1])
                epoch_tracker.total_loss += current_loss
                epoch_tracker.processed += sum(actual_lengths)
                epoch_tracker.iteration += 1

                for hook in self.hooks:
                    hook(session, epoch, epoch_tracker.iteration, self.model, current_loss, epoch_tracker.processed)

            evals = [minimization_op, loss]
            iterate_batch(evals, self.model, batcher, session, iter_hook)

            print("Training perplexity %f" % np.exp((epoch_tracker.total_loss/epoch_tracker.processed)))

            # calling post-epoch hooks
            for hook in self.hooks:
                hook(session, epoch, 0, self.model.logits, 0, epoch_tracker.processed)
