"""Replay a training batch on CUDA without fixing its samples or its learning rate."""

from collections.abc import Callable

import torch

WARMUP = 8


class CudaBackward:
    def __init__(self, backward: Callable[[torch.Tensor, torch.Tensor], None], rng: torch.Generator) -> None:
        self.backward = backward
        self.rng = rng
        self.stream = torch.cuda.Stream(device=rng.device)
        self.warmup = WARMUP
        self.graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}

    def __call__(self, branches: torch.Tensor, winners: torch.Tensor) -> None:
        if self.warmup:
            # Warm the capture stream with real updates, without advancing the sampler twice.
            current = torch.cuda.current_stream(self.rng.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                self.backward(branches, winners)
            current.wait_stream(self.stream)
            self.warmup -= 1
            return

        # Whole permutations split unevenly. Keep one pair of fixed addresses per observed shape.
        shape = len(branches), len(winners)
        if shape not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            graph.register_generator_state(self.rng)
            b = torch.empty_like(branches)
            w = torch.empty_like(winners)
            with torch.cuda.graph(graph, stream=self.stream):
                self.backward(b, w)
            self.graphs[shape] = graph, b, w
        graph, b, w = self.graphs[shape]
        b.copy_(branches)
        w.copy_(winners)
        graph.replay()
