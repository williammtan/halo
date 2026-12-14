"""Inkling-2-Mini's loop message read moved inside each looped layer's gradient checkpoint (start-up patch)."""

from halo.models.gradient_checkpointing import patch_layer_forward


class DeferredMessages:
    """What the message read takes, handed to a looped layer in place of its result."""

    def __init__(self, block_states, hidden_states, index):
        self.block_states, self.hidden_states, self.index = block_states, hidden_states, index


def install_deferred_messages(base) -> int:
    """A looped layer of a later pass takes the previous pass's block states and hidden state as positional inputs and
    reads its messages inside its own checkpoint, so the fp32 messages are not held from the forward to the backward.
    Returns the number of looped layers patched."""
    # FSDP2 swaps a wrapped module's class, so the text model is found by what it holds.
    text = next(m for m in base.modules() if hasattr(m, "message_input") and hasattr(m, "layers"))
    reader = text.message_input
    read = type(reader).forward

    def message_forward(block_states, partial_block_states, loop_layer_idx, read_now=False):
        if read_now:
            return read(reader, block_states, partial_block_states, loop_layer_idx)
        return DeferredMessages(block_states, partial_block_states, loop_layer_idx)

    reader.forward = message_forward

    def unpack(_module, args, kwargs):
        if len(args) > 2 and isinstance(args[2], DeferredMessages):
            deferred = args[2]
            args = (args[0], args[1], deferred.block_states, deferred.hidden_states, *args[3:])
            return args, {**kwargs, "deferred_message_index": deferred.index}
        return None

    loop_layers = [layer for layer in text.layers if hasattr(layer, "q_message_gate")]
    owners = {next(c for c in type(layer).__mro__ if "forward" in vars(c)) for layer in loop_layers}
    for cls in owners:
        upstream = cls.forward

        def forward(
            self, hidden_states, block_states, messages=None, previous_hidden_states=None, _upstream=upstream, **kwargs
        ):
            index = kwargs.pop("deferred_message_index", None)
            if index is not None:
                # Through the reader's own call, so an FSDP2 group holding it gathers its weights.
                messages = reader(messages, previous_hidden_states, index, read_now=True)
            return _upstream(self, hidden_states, block_states, messages, **kwargs)

        patch_layer_forward(cls, forward)
    for layer in loop_layers:
        # Ahead of FSDP2's own pre-forward hook, which would otherwise see the placeholder.
        layer.register_forward_pre_hook(unpack, with_kwargs=True, prepend=True)
    return len(loop_layers)
