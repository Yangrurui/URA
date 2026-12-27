"""One Warp thread per trajectory end. No atomics or cross-episode reads."""

import torch
import warp as wp


# A fused multiply-add would round only once and change the trained decoder.
@wp.kernel(module="unique", module_options={"fuse_fp": False}, enable_backward=False)
def _advantage_suffix(values: wp.array(dtype=wp.float32), connected: wp.array(dtype=wp.bool), decay: float):
    index = wp.tid()
    if connected[index]:
        return
    running = values[index]
    while index > 0:
        index -= 1
        if not connected[index]:
            break
        running = values[index] + decay * running
        values[index] = running


def accumulate(advantage, connected, decay):
    wp.init()
    wp.launch(
        _advantage_suffix,
        dim=len(advantage),
        inputs=[wp.from_torch(advantage), wp.from_torch(connected), decay],
        stream=wp.stream_from_torch(torch.cuda.current_stream(advantage.device)),
    )
