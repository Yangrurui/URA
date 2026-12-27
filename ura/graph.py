"""CUDA replay for repeated fixed-shape training within one model and morphology."""

import gc
import os
from contextlib import contextmanager

import torch


@contextmanager
def capture(stream):
    """Postpone cyclic GC so Warp finalizers cannot free CUDA memory mid-capture."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.device(stream.device):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                yield graph
    finally:
        if enabled:
            gc.enable()


class BackwardReplay:
    """Own one forward/backward graph. The caller still clips and steps the optimizer.

    Keep the instance local to a fixed model, role, shape and environment. Sampling
    happens outside the graph. The only graph inputs that change storage are the
    sampled batch and outgoing gradient references. Outputs are borrowed until
    the next call, so persistent logs must use copies.
    """

    def __init__(self, enabled=None):
        self.enabled = os.getenv("URA_CUDA_GRAPHS", "1") == "1" if enabled is None else enabled
        self.graph = None
        self.warmups = 0
        self.warmup_steps = 2

    def __call__(self, backward, batch, params):
        device = next(iter(batch.values())).device
        if not self.enabled or device.type != "cuda":
            return backward(batch)
        if not self.warmups and self.graph is None:
            self.stream = torch.cuda.Stream(device=device)
            if not self.warmup_steps and params:
                # Autograd's CUDA worker needs a cuBLAS handle before capture.
                # Initialize it without consuming a training batch or random draw.
                probe = torch.ones((2, 2), device=device, requires_grad=True)
                (probe @ probe).sum().backward()
        if self.warmups < self.warmup_steps:
            self.warmups += 1
            caller = torch.cuda.current_stream(device)
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                result = backward(batch)
            caller.wait_stream(self.stream)
            return result
        if self.graph is None:
            self.parameters = tuple(params)
            self.buffers = {k: x.clone() for k, x in batch.items()}
            with capture(self.stream) as graph:
                self.result = backward(self.buffers)
            self.graph = graph
            self.grads = [(p, p.grad) for p in self.parameters if p.grad is not None]
        else:
            if self.buffers.keys() != batch.keys() or tuple(map(id, params)) != tuple(map(id, self.parameters)):
                raise ValueError("Replay fields or parameters changed")
            for key, tensor in self.buffers.items():
                x = batch[key]
                if x.shape != tensor.shape or x.dtype != tensor.dtype or x.device != tensor.device:
                    raise ValueError(f"Replay batch field changed: {key}")
                tensor.copy_(x)
            for param, grad in self.grads:
                param.grad = grad
        self.graph.replay()
        return self.result


class ForwardReplay(BackwardReplay):
    """Inference on fixed input layouts, borrowed results, no optimizer or parameter gradients."""

    def __call__(self, forward, batch):
        if torch.is_grad_enabled():
            return forward(batch)
        return super().__call__(forward, batch, ())
