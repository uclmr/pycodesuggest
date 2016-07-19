import tensorflow as tf
import numpy as np


def iterate_batch(evals, model, batcher, session, hook):
    num_evals = len(evals)
    attention_model = hasattr(model, "var_mask")

    for c, m in model.final_state[0] if attention_model else model.final_state:
        evals.append(c)
        evals.append(m)

    if attention_model:
        for attn_state in model.final_state[1]:
            evals.append(attn_state)

    for batch in batcher:
        state = []
        for c, m in model.initial_state[0] if attention_model else model.initial_state:
            state.append((c.eval(), m.eval()))
        if attention_model:
            att_states = [s.eval() for s in list(model.initial_state[1])]

        for seq_batch in batcher.sequence_iterator(batch):
            input_data, targets, var_flags, actual_lengths = seq_batch

            feed_dict = {
                model.input_data: input_data,
                model.targets: targets,
                model.actual_lengths: actual_lengths
            }
            if attention_model:
                feed_dict[model.var_mask] = var_flags  # TODO: Replace this with something more generic

            for i, (c, m) in enumerate(model.initial_state[0]) if attention_model else enumerate(model.initial_state):
                feed_dict[c], feed_dict[m] = state[i]

            if attention_model:
                for i in range(len(model.initial_state[1])):
                    feed_dict[model.initial_state[1][i]] = att_states[i]

            results = session.run(evals, feed_dict=feed_dict)
            state_start = num_evals
            state_end = len(evals) - (1 if attention_model else 0)

            state_flat = results[state_start:state_end]
            state = [state_flat[i:i+2] for i in range(0, len(state_flat), 2)]
            if attention_model:
                att_states = results[state_end:]

            hook(results[0:num_evals], actual_lengths)


class Trainer(object):

    """
    Object representing a TensorFlow trainer.
    """

    class Tracker:
        def __init__(self):
            self.total_loss = 0.0
            self.processed = 0.0
            self.iteration = 1

    def __init__(self, optimizer, epochs, hooks, model, minimization_op=None):
        self.loss = None
        self.optimizer = optimizer
        self.epochs = epochs
        self.hooks = hooks
        self.minimization_op = minimization_op
        self.model = model

    def __call__(self, batcher, loss, session, learning_rate, lr_decay, load_func=None):
        self.loss = loss
        minimization_op = self.minimization_op or self.optimizer.minimize(loss)

        init = tf.initialize_all_variables()
        session.run(init)

        if load_func is not None:
            load_func()

        for hook in self.hooks:
            hook(session, 0, 0, self.model.logits, 0, 0)

        start_decaying = self.epochs // 4

        for epoch in range(1, self.epochs+1):
            epoch_tracker = Trainer.Tracker()

            def iter_hook(results, actual_lengths):
                current_loss = sum(results[1])
                epoch_tracker.total_loss += current_loss
                epoch_tracker.processed += sum(actual_lengths)
                epoch_tracker.iteration += 1

                for hook in self.hooks:
                    hook(session, epoch, epoch_tracker.iteration, self.model, current_loss, epoch_tracker.processed)

            lr = learning_rate if epoch < start_decaying else learning_rate * lr_decay
            self.model.assign_lr(session, lr)

            evals = [minimization_op, loss]
            iterate_batch(evals, self.model, batcher, session, iter_hook)

            print("Training perplexity %f" % np.exp((epoch_tracker.total_loss/epoch_tracker.processed)))

            # calling post-epoch hooks
            for hook in self.hooks:
                hook(session, epoch, 0, self.model.logits, 0, epoch_tracker.processed)
