"""Shared CUDA graph and per-world failure handling for fixed-size batches."""

import torch


class Batch:
    def __init__(self, worlds, dt, precision, device):
        if (
            type(worlds) is not int
            or worlds < 1
            or not 0 < dt < float("inf")
            or precision not in ("float32", "float64")
            or torch.device(device).type != "cuda"
        ):
            raise ValueError("Expected positive batch size, timestep and CUDA precision")
        self.worlds, self.dt = worlds, float(dt)
        self.invalid = torch.zeros(worlds, dtype=torch.bool, device=device)
        self.device = self.invalid.device
        self.dtype = getattr(torch, precision)
        self._graph = None
        self._state = []
        self._diagnostics = []

    def _tensor(self, a):
        return (
            torch.as_tensor(
                a.copy() if hasattr(a, "flags") else a, device=self.device, dtype=self.dtype
            )
            .detach()
            .clone()
        )

    def _repeat(self, a):
        x = self._tensor(a)
        return x.unsqueeze(0).expand(self.worlds, *x.shape).clone()

    def _publish(self, bad, *next_state):
        for result in next_state:
            bad = bad | ~torch.isfinite(result).flatten(1).all(1)
        self.invalid.logical_or_(bad)
        for state, result in zip(self._state, next_state, strict=True):
            mask = self.invalid.view((-1,) + (1,) * (state.ndim - 1))
            state.copy_(torch.where(mask, state, result))

    @torch.no_grad()
    def step(self, *, check=True):
        """Advance valid worlds. Errors stay latched until reset by the caller."""
        with torch.cuda.device(self.device):
            if self._graph is None:
                self._advance()
            else:
                self._graph.replay()
            if check and self.invalid.any():
                raise FloatingPointError("Invalid world state or unstable step. Inspect invalid")

    @torch.no_grad()
    def capture(self):
        """Record a CUDA graph without advancing time. Update inputs in place."""
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fields = [*self._state, *self._diagnostics, self.invalid]
                backup = [a.clone() for a in fields]
                try:
                    self._advance()
                finally:
                    for a, b in zip(fields, backup, strict=True):
                        a.copy_(b)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._advance()
            self._graph = graph
