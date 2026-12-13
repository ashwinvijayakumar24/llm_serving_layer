"""Tensor-parallel plumbing: rank/world bookkeeping and the two collectives TP needs."""

from serving.parallel.context import ParallelContext, single_process

__all__ = ["ParallelContext", "single_process"]
