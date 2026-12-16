"""Reproduces OSS-004 on a machine with no GPU: pip install sglang==1.0.0, then run."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import sglang.srt.observability.metrics_collector as mc
from prometheus_client import REGISTRY, CollectorRegistry, generate_latest, multiprocess

# The scheduler collector reads the server's published config; stub what it needs.
mc.get_schedule = lambda: SimpleNamespace(
    prefill_delayer_max_delay_passes=10,
    prefill_delayer_forward_passes_buckets=None,
    prefill_delayer_wait_seconds_buckets=None,
)
labels = {"model_name": "m", "moe_ep_rank": 1}
sched = mc.SchedulerMetricsCollector(labels=labels, server_args=MagicMock())
radix = mc.RadixCacheMetricsCollector(labels=labels)
NAMES = ("scheduler_idle_seconds_total", "num_retracted_requests_total", "evicted_tokens_total")


def show(title):
    reg = REGISTRY
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        reg = CollectorRegistry()
        multiprocess.MultiProcessCollector(reg)
    print(title)
    lines = generate_latest(reg).decode().splitlines()
    for name in NAMES:
        hits = [x for x in lines if x.startswith("sglang:" + name)]
        print("  ", name, "->", hits or "MISSING")


show("at startup")
sched.num_retracted_reqs_total.labels(**labels)
radix.eviction_num_tokens.labels(**labels)
show("after creating the labelled child, no increment")
