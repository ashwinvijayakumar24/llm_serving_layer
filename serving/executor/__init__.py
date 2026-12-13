"""Executors: carry out a scheduler's `SchedulerOutput` on one or more GPUs."""

from serving.executor.base import Executor
from serving.executor.uniproc import UniprocExecutor

__all__ = ["Executor", "UniprocExecutor"]
