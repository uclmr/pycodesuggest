import tensorflow as tf
from tensorflow.python.ops import rnn_cell


def _rnn_step(time, sequence_length, zero_output, state, call_cell, state_size):
    state = list(rnn_cell._unpacked_state(state))
    state_shape = [s.get_shape() for s in state]

    def _copy_some_through(new_output, new_state):
        copy_cond = (time >= sequence_length)
        return ([tf.select(copy_cond, zero_output, new_output)]
                + [tf.select(copy_cond, old_s, new_s)
                   for (old_s, new_s) in zip(state, new_state)])

    new_output, new_state = call_cell()
    new_state = (list(rnn_cell._unpacked_state(new_state)))
    final_output_and_state = _copy_some_through(new_output, new_state)
    (final_output, final_state) = (
        final_output_and_state[0], final_output_and_state[1:])

    final_output.set_shape(zero_output.get_shape())
    for final_state_i, state_shape_i in zip(final_state, state_shape):
        final_state_i.set_shape(state_shape_i)

    return final_output, rnn_cell._packed_state(structure=state_size, state=final_state)


def _dynamic_rnn_loop(cell, inputs, initial_state, parallel_iterations, sequence_length):
    state = initial_state
    input_shape = tf.shape(inputs)
    (time_steps, batch_size, _) = tf.unpack(input_shape, 3)

    inputs_got_shape = inputs.get_shape().with_rank(3)
    (const_time_steps, const_batch_size, const_depth) = inputs_got_shape.as_list()

    # Prepare dynamic conditional copying of state & output
    zero_output = tf.zeros(
        tf.pack([batch_size, cell.output_size]), inputs.dtype)

    time = tf.constant(0, dtype=tf.int32, name="time")
    state_size = cell.state_size
    state = rnn_cell._unpacked_state(state)
    with tf.op_scope([], "dynamic_rnn") as scope:
        base_name = scope

    output_ta = tf.TensorArray(
        dtype=inputs.dtype, size=time_steps,
        tensor_array_name=base_name + "output")

    input_ta = tf.TensorArray(
        dtype=inputs.dtype, size=time_steps,
        tensor_array_name=base_name + "input")

    input_ta = input_ta.unpack(inputs)

    def _time_step(time, output_ta_t, *state):
        input_t = input_ta.read(time)
        # Restore some shape information
        input_t.set_shape([const_batch_size, const_depth])

        # Pack state back up for use by cell
        state = (rnn_cell._packed_state(structure=state_size, state=state))

        call_cell = lambda: cell(input_t, state)

        (output, new_state) = _rnn_step(
            time=time,
            sequence_length=sequence_length,
            zero_output=zero_output,
            state=state,
            call_cell=call_cell,
            state_size=state_size)

        new_state = (tuple(rnn_cell._unpacked_state(new_state)))
        output_ta_t = output_ta_t.write(time, output)
        return (time + 1, output_ta_t) + new_state

    final_loop_vars = tf.while_loop(
        cond=lambda time, *_: time < time_steps,
        body=_time_step,
        loop_vars=(time, output_ta) + tuple(state),
        parallel_iterations=parallel_iterations,
        swap_memory=False)

    (output_final_ta, final_state) = (final_loop_vars[1], final_loop_vars[2:])

    final_outputs = output_final_ta.pack()
    # Restore some shape information
    final_outputs.set_shape([
        const_time_steps, const_batch_size, cell.output_size])

    # Unpack final state if not using state tuples.
    final_state = (rnn_cell._packed_state(structure=cell.state_size, state=final_state))

    return final_outputs, final_state


def rnn(cell, inputs, initial_state, actual_lengths):
    inputs = tf.transpose(inputs, [1, 0, 2])  # (B,T,D) => (T,B,D)
    parallel_iterations = 32
    sequence_length = tf.to_int32(actual_lengths)
    sequence_length = tf.identity(sequence_length, name="sequence_length")
    with tf.variable_scope("RNN") as varscope:
        if varscope.caching_device is None:
            varscope.set_caching_device(lambda op: op.device)

    state = initial_state

    (outputs, final_state) = _dynamic_rnn_loop(
        cell, inputs, state, parallel_iterations=parallel_iterations, sequence_length=sequence_length)

    outputs = tf.transpose(outputs, [1, 0, 2])  # (T,B,D) => (B,T,D)
    return outputs, final_state
