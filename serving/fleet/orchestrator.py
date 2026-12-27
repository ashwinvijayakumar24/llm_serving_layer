"""
Replica orchestrators: the thing that actually starts and stops replicas.

The interface is small on purpose. It says nothing about routing, draining or
health; the `FleetController` owns those, so every orchestrator gets the same
drain-before-stop behaviour for free and none can get it wrong.

    current()        what exists, and in which lifecycle state
    start()          begin one new replica; returns at once (it is STARTING)
    stop(id)         terminate one replica. The caller has already drained it.
    capacity()       the most replicas this orchestrator can run at once
"""

from __future__ import annotations

import itertools
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable


class ReplicaState(StrEnum):
    STARTING = "starting"
    """Process exists; /health not yet 200 (loading weights, capturing graphs)."""
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"
    """Exited on its own, or never became ready within the start timeout."""


@dataclass
class ReplicaInfo:
    replica_id: str
    url: str
    state: ReplicaState
    started_at: float
    ready_at: float | None = None
    slot: str | None = None
    """Orchestrator-specific placement: a GPU index, a pod name."""

    @property
    def cold_start_s(self) -> float | None:
        """Process start -> /health 200. The floor on how fast any autoscaler can react."""
        return None if self.ready_at is None else self.ready_at - self.started_at


@runtime_checkable
class ReplicaOrchestrator(Protocol):
    def current(self) -> list[ReplicaInfo]: ...
    def start(self) -> ReplicaInfo: ...
    def stop(self, replica_id: str) -> None: ...
    def capacity(self) -> int: ...
    def poll(self) -> None:
        """Advance lifecycle states (STARTING -> READY / FAILED). Cheap; call often."""


# ---------------------------------------------------------------------------
# In-memory: tests, and the simulator
# ---------------------------------------------------------------------------


@dataclass
class InMemoryOrchestrator:
    """
    A fake with a configurable start delay, driven by an injected clock. Lets the
    controller and autoscaler be tested end to end, including cold start, with
    no processes and no sleeping.
    """

    max_replicas: int = 8
    start_delay_s: float = 30.0
    time_fn: Callable[[], float] = time.monotonic
    url_fn: Callable[[str], str] = lambda rid: f"http://mock/{rid}"
    replicas: dict[str, ReplicaInfo] = field(default_factory=dict)
    _ids: itertools.count = field(default_factory=lambda: itertools.count())
    started: int = 0
    stopped: int = 0

    def current(self) -> list[ReplicaInfo]:
        return [r for r in self.replicas.values()
                if r.state not in (ReplicaState.STOPPED, ReplicaState.FAILED)]

    def capacity(self) -> int:
        return self.max_replicas

    def start(self) -> ReplicaInfo:
        if len(self.current()) >= self.max_replicas:
            raise RuntimeError("at capacity")
        rid = f"r{next(self._ids)}"
        info = ReplicaInfo(rid, self.url_fn(rid), ReplicaState.STARTING, self.time_fn())
        self.replicas[rid] = info
        self.started += 1
        return info

    def stop(self, replica_id: str) -> None:
        r = self.replicas.get(replica_id)
        if r is not None and r.state is not ReplicaState.STOPPED:
            r.state = ReplicaState.STOPPED
            self.stopped += 1

    def poll(self) -> None:
        now = self.time_fn()
        for r in self.replicas.values():
            if r.state is ReplicaState.STARTING and now - r.started_at >= self.start_delay_s:
                r.state = ReplicaState.READY
                r.ready_at = now


# ---------------------------------------------------------------------------
# Processes on one node (Slurm)
# ---------------------------------------------------------------------------


def _http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 — local replica
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


class ProcessOrchestrator:
    """
    Replica processes on the node this runs on, one per slot.

    A slot is usually a GPU index, passed to the child as CUDA_VISIBLE_DEVICES.
    Several slots may name the same GPU (`slots=["0","0","0","0"]`) to run small
    replicas side by side on one large GPU. That is how the Slurm variant gets a
    multi-replica fleet out of a 1-GPU Slurm job; the replicas then share the
    GPU's compute, which the write-up must say.

    `command` is a template formatted with {port} and {replica_id}; the child
    gets `env` plus CUDA_VISIBLE_DEVICES. Logs go to `log_dir/<replica_id>.log`.
    """

    def __init__(
        self,
        command: str,
        slots: Sequence[str],
        *,
        base_port: int = 8100,
        host: str = "127.0.0.1",
        env: dict[str, str] | None = None,
        log_dir: str | Path = "logs/fleet",
        start_timeout_s: float = 900.0,
        health_check: Callable[[str], bool] = lambda url: _http_ok(f"{url}/health"),
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.command = command
        self.slots = list(slots)
        self.base_port = base_port
        self.host = host
        self.env = dict(env or {})
        self.log_dir = Path(log_dir)
        self.start_timeout_s = start_timeout_s
        self.health_check = health_check
        self.time_fn = time_fn
        self._ids = itertools.count()
        self.replicas: dict[str, ReplicaInfo] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._ports: dict[str, int] = {}
        self._stop_sent: dict[str, float] = {}
        self.stop_grace_s = 20.0

    def capacity(self) -> int:
        return len(self.slots)

    def current(self) -> list[ReplicaInfo]:
        """Replicas that count toward the fleet. A STOPPING one does not: it has
        been drained and is only waiting to exit, though it still holds its slot."""
        return [r for r in self.replicas.values()
                if r.state in (ReplicaState.STARTING, ReplicaState.READY)]

    def _free_slot(self) -> str:
        used = [r.slot for r in self.replicas.values()
                if r.state in (ReplicaState.STARTING, ReplicaState.READY,
                               ReplicaState.STOPPING)]
        for s in self.slots:
            if s in used:
                used.remove(s)
            else:
                return s
        raise RuntimeError(f"no free slot: {len(self.current())}/{len(self.slots)} in use")

    def _free_port(self) -> int:
        used = set(self._ports.values())
        port = self.base_port
        while port in used:
            port += 1
        return port

    def start(self) -> ReplicaInfo:
        slot = self._free_slot()
        rid = f"r{next(self._ids)}"
        port = self._free_port()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self.env, "CUDA_VISIBLE_DEVICES": slot,
               "FLEET_REPLICA_ID": rid}
        cmd = self.command.format(port=port, replica_id=rid)
        log = open(self.log_dir / f"{rid}.log", "w")  # noqa: SIM115 — child owns it
        proc = subprocess.Popen(shlex.split(cmd), env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        info = ReplicaInfo(rid, f"http://{self.host}:{port}", ReplicaState.STARTING,
                           self.time_fn(), slot=slot)
        self.replicas[rid] = info
        self._procs[rid] = proc
        self._ports[rid] = port
        return info

    def poll(self) -> None:
        """
        Advance every replica's state. May block for a health request per
        STARTING replica (1 s timeout), so a router calls it off its event loop.
        """
        now = self.time_fn()
        for rid, r in self.replicas.items():
            proc = self._procs.get(rid)
            if r.state is ReplicaState.STOPPING:
                if proc is None or proc.poll() is not None:
                    r.state = ReplicaState.STOPPED
                    self._ports.pop(rid, None)
                elif now - self._stop_sent.get(rid, now) > self.stop_grace_s:
                    os.killpg(proc.pid, signal.SIGKILL)
                continue
            if r.state in (ReplicaState.STARTING, ReplicaState.READY) and proc is not None \
                    and proc.poll() is not None:
                r.state = ReplicaState.FAILED
                self._ports.pop(rid, None)
                continue
            if r.state is ReplicaState.STARTING:
                if self.health_check(r.url):
                    r.state = ReplicaState.READY
                    r.ready_at = now
                elif now - r.started_at > self.start_timeout_s:
                    self._kill(rid)
                    r.state = ReplicaState.FAILED

    def _kill(self, rid: str, grace_s: float = 20.0) -> None:
        proc = self._procs.get(rid)
        if proc is None or proc.poll() is not None:
            return
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

    def stop(self, replica_id: str) -> None:
        """SIGTERM and return; `poll()` reaps it, escalating to SIGKILL after
        `stop_grace_s`. Non-blocking so a router's event loop never waits on it."""
        r = self.replicas.get(replica_id)
        if r is None or r.state in (ReplicaState.STOPPED, ReplicaState.STOPPING):
            return
        proc = self._procs.get(replica_id)
        r.state = ReplicaState.STOPPING
        self._stop_sent[replica_id] = self.time_fn()
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)

    def shutdown(self) -> None:
        """Blocking stop of everything; for teardown only."""
        for rid in list(self.replicas):
            self._kill(rid)
            self.replicas[rid].state = ReplicaState.STOPPED
