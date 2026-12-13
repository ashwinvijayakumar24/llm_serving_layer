"""
KubernetesOrchestrator: the `ReplicaOrchestrator` protocol over a Deployment.

The fleet router's `FleetController` and `Autoscaler` are unchanged; only the
thing that starts and stops replicas differs. On a GPU node that is
`ProcessOrchestrator` (child processes); here it is the Deployment's
`.spec.replicas`, changed with `kubectl`.

Why `kubectl` and not the Python client: it is one static binary in the router
image, it uses the pod's ServiceAccount automatically (in-cluster config), and
every call is a command a human can paste into a terminal to see the same thing.
The `run` callable is injectable so tests feed canned JSON with no cluster.

Mapping
-------
    replica id   pod name
    url          http://<podIP>:<port>
    STARTING     Pending, or Running but not Ready (startup/readiness probe not yet passing)
    READY        Running and the Ready condition is True
    STOPPING     the pod has a deletionTimestamp (Kubernetes is terminating it)
    FAILED       phase Failed, or a container in CrashLoopBackOff / image-pull error

`poll()` makes ONE call, `kubectl get pods -l <selector> -o json`. `start()` and
`stop()` make two or three short calls each; they run only on a scale decision.

Scale-up placeholders
---------------------
`start()` raises `.spec.replicas` by one and returns at once. The new pod does
not exist yet (the Deployment controller has to create it), so `start()` returns
a STARTING placeholder (`pending-<n>`) and `current()` keeps counting it until a
poll sees as many live pods as replicas requested. Without that, the
controller would see n unchanged on its next tick and start another replica.

Scale-down: the pod-deletion-cost trick
---------------------------------------
The controller drains ONE specific replica in the router (no new work, wait for
in-flight to reach zero) and then calls `stop(that_pod)`. Lowering
`.spec.replicas` alone would not do: the ReplicaSet controller chooses which pod
to delete by its own ranking, so it could remove a busy pod and cut its streams
while the drained, idle pod lives on.

The annotation `controller.kubernetes.io/pod-deletion-cost` (beta, on by
default since Kubernetes 1.22) is that ranking's hook: among otherwise-equal
pods, the one with the LOWEST cost is deleted first. So `stop()` first sets
the drained pod's cost to -1000 (every other pod defaults to 0), then lowers
`.spec.replicas` by one. Kubernetes removes that pod, and its preStop hook and
termination grace period finish anything left.

The caveat, stated: the cost is consulted only after the ReplicaSet's earlier
criteria. Unscheduled < Pending < Running, and not-Ready < Ready. A not-Ready
pod would be removed before the drained Ready one. The controller already picks
STARTING replicas as scale-down victims first, so this only matters when it
removes more replicas than are starting. Deleting the pod directly instead
races the ReplicaSet, which would immediately create a replacement.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from serving.fleet.orchestrator import ReplicaInfo, ReplicaState

DELETION_COST = "controller.kubernetes.io/pod-deletion-cost"
_BAD_WAITING = {"CrashLoopBackOff", "ErrImagePull", "ImagePullBackOff",
                "CreateContainerConfigError", "InvalidImageName"}

Runner = Callable[[Sequence[str]], str]
"""Takes kubectl's arguments (without the binary), returns stdout; raises on failure."""


class KubectlError(RuntimeError):
    pass


def kubectl_runner(binary: str = "kubectl", timeout_s: float = 15.0) -> Runner:
    def run(args: Sequence[str]) -> str:
        proc = subprocess.run([binary, *args], capture_output=True, text=True,
                              timeout=timeout_s, check=False)
        if proc.returncode != 0:
            raise KubectlError(f"kubectl {' '.join(args)}: {proc.stderr.strip()}")
        return proc.stdout
    return run


def _ts(raw: str | None) -> float | None:
    """RFC 3339 (`2026-12-12T10:00:00Z`) -> epoch seconds."""
    if not raw:
        return None
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()


def pod_state(pod: dict) -> ReplicaState:
    meta, status = pod.get("metadata", {}), pod.get("status", {})
    if meta.get("deletionTimestamp"):
        return ReplicaState.STOPPING
    phase = status.get("phase", "Pending")
    if phase in ("Failed", "Succeeded"):
        return ReplicaState.FAILED
    for cs in status.get("containerStatuses") or []:
        reason = ((cs.get("state") or {}).get("waiting") or {}).get("reason")
        if reason in _BAD_WAITING:
            return ReplicaState.FAILED
    if phase == "Running":
        for c in status.get("conditions") or []:
            if c.get("type") == "Ready" and c.get("status") == "True":
                return ReplicaState.READY
    return ReplicaState.STARTING


@dataclass
class _Pod:
    info: ReplicaInfo
    ip: str | None


class KubernetesOrchestrator:
    def __init__(
        self,
        deployment: str,
        selector: str,
        *,
        namespace: str = "default",
        port: int = 8000,
        max_replicas: int = 4,
        run: Runner | None = None,
        time_fn: Callable[[], float] = time.monotonic,
        wall_fn: Callable[[], float] = time.time,
    ) -> None:
        self.deployment = deployment
        self.selector = selector
        self.namespace = namespace
        self.port = port
        self.max_replicas = max_replicas
        self.run = run or kubectl_runner()
        self.time_fn = time_fn
        self.wall_fn = wall_fn
        self.pods: dict[str, _Pod] = {}
        self._placeholders: list[ReplicaInfo] = []
        self._ids = itertools.count()
        self._desired: int | None = None
        self.stopping: set[str] = set()
        """Pods we asked Kubernetes to remove; STOPPING until they vanish."""
        self.calls = 0
        self.errors: list[str] = []

    @classmethod
    def from_env(cls) -> KubernetesOrchestrator:
        env = os.environ
        return cls(
            env.get("FLEET_K8S_DEPLOYMENT", "mock-replica"),
            env.get("FLEET_K8S_SELECTOR", "app=mock-replica"),
            namespace=env.get("FLEET_K8S_NAMESPACE", "default"),
            port=int(env.get("FLEET_K8S_PORT", "8000")),
            max_replicas=int(env.get("FLEET_MAX", "4")),
        )

    # -- kubectl ----------------------------------------------------------

    def _kubectl(self, *args: str) -> str:
        self.calls += 1
        return self.run(["-n", self.namespace, *args])

    def _get_replicas(self) -> int:
        out = self._kubectl("get", "deployment", self.deployment,
                            "-o", "jsonpath={.spec.replicas}")
        return int(out.strip() or 0)

    def _scale(self, current: int, to: int) -> None:
        # --current-replicas makes it a compare-and-set: if someone else changed
        # the count since we read it, kubectl fails rather than clobbering it.
        self._kubectl("scale", "deployment", self.deployment,
                      f"--current-replicas={current}", f"--replicas={to}")
        self._desired = to

    def _to_mono(self, wall: float | None) -> float | None:
        """A Kubernetes timestamp in the controller's (monotonic) clock domain."""
        if wall is None:
            return None
        return self.time_fn() - (self.wall_fn() - wall)

    # -- protocol ---------------------------------------------------------

    def capacity(self) -> int:
        return self.max_replicas

    def _live(self) -> list[ReplicaInfo]:
        return [p.info for p in self.pods.values()
                if p.info.state in (ReplicaState.STARTING, ReplicaState.READY)]

    def current(self) -> list[ReplicaInfo]:
        live = self._live()
        want = self._desired if self._desired is not None else len(live)
        missing = max(0, want - len(live))
        return live + self._placeholders[:missing]

    def poll(self) -> None:
        try:
            desired = self._desired if self._desired is not None else self._get_replicas()
            body = json.loads(self._kubectl("get", "pods", "-l", self.selector, "-o", "json"))
        except Exception as exc:  # noqa: BLE001 — a failed poll keeps the last view
            self.errors.append(repr(exc))
            del self.errors[:-20]
            return
        self._desired = desired
        seen: dict[str, _Pod] = {}
        for pod in body.get("items", []):
            meta, status = pod.get("metadata", {}), pod.get("status", {})
            name = meta["name"]
            state = pod_state(pod)
            if name in self.stopping and state is not ReplicaState.FAILED:
                state = ReplicaState.STOPPING
            ip = status.get("podIP")
            prev = self.pods.get(name)
            if prev is not None:
                info = prev.info
                info.state = state
                if ip:
                    info.url = f"http://{ip}:{self.port}"
            else:
                started = self._to_mono(_ts(meta.get("creationTimestamp"))) or self.time_fn()
                info = ReplicaInfo(name, f"http://{ip}:{self.port}" if ip else "",
                                   state, started, slot=name)
            if state is ReplicaState.READY and info.ready_at is None:
                ready = next((c for c in status.get("conditions") or []
                              if c.get("type") == "Ready"), {})
                info.ready_at = self._to_mono(_ts(ready.get("lastTransitionTime"))) \
                    or self.time_fn()
            if state is ReplicaState.READY and not ip:
                info.state = ReplicaState.STARTING   # no address to route to yet
            seen[name] = _Pod(info, ip)
        for name in list(self.pods):
            if name not in seen:
                self.stopping.discard(name)
        self.pods = seen
        if self._desired is not None and len(self._live()) >= self._desired:
            self._placeholders.clear()

    def start(self) -> ReplicaInfo:
        if self._desired is None:
            # Never seen the cluster: current() is empty because we are blind,
            # not because there are no replicas. Scaling up now could overshoot.
            raise RuntimeError("no successful poll yet; refusing to scale blind")
        n = self._get_replicas()
        if n >= self.max_replicas:
            raise RuntimeError(f"at capacity: deployment already wants {n}")
        self._scale(n, n + 1)
        info = ReplicaInfo(f"pending-{next(self._ids)}", "", ReplicaState.STARTING,
                           self.time_fn())
        self._placeholders.append(info)
        return info

    def stop(self, replica_id: str) -> None:
        """Annotate the pod as cheapest to delete, then scale down by one."""
        ph = next((p for p in self._placeholders if p.replica_id == replica_id), None)
        if ph is not None:
            # Never became a pod we know of: removing one replica takes the
            # newest not-Ready pod, which is the one it would have been.
            self._placeholders.remove(ph)
        elif replica_id in self.pods:
            if replica_id in self.stopping:
                return
            try:
                self._kubectl("annotate", "pod", replica_id, "--overwrite",
                              f"{DELETION_COST}=-1000")
            except KubectlError as exc:
                # Pod already gone (killed by hand, evicted): the ReplicaSet has
                # replaced it, and scaling down removes that replacement.
                self.errors.append(repr(exc))
            self.stopping.add(replica_id)
            self.pods[replica_id].info.state = ReplicaState.STOPPING
        else:
            return
        n = self._get_replicas()
        if n > 0:
            self._scale(n, n - 1)
