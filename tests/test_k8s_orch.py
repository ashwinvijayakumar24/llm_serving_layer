"""KubernetesOrchestrator against a fake `kubectl`: no cluster, canned JSON."""

from __future__ import annotations

import json

import pytest

from serving.fleet.autoscaler import Autoscaler, AutoscalerConfig
from serving.fleet.controller import FleetController
from serving.fleet.k8s_orch import DELETION_COST, KubectlError, KubernetesOrchestrator, pod_state
from serving.fleet.orchestrator import ReplicaOrchestrator, ReplicaState
from serving.router.health import HealthConfig, ReplicaPool

T0 = "2026-12-12T10:00:00Z"


def pod(name, *, phase="Running", ready=True, ip="10.0.0.1", deleting=False, waiting=None):
    p = {"metadata": {"name": name, "creationTimestamp": T0, "annotations": {}},
         "status": {"phase": phase,
                    "conditions": [{"type": "Ready", "status": "True" if ready else "False",
                                    "lastTransitionTime": "2026-12-12T10:00:05Z"}]}}
    if ip:
        p["status"]["podIP"] = ip
    if deleting:
        p["metadata"]["deletionTimestamp"] = "2026-12-12T10:01:00Z"
    if waiting:
        p["status"]["containerStatuses"] = [{"state": {"waiting": {"reason": waiting}}}]
    return p


class FakeKubectl:
    """Records every call; answers get/scale/annotate from a tiny model."""

    def __init__(self, pods, replicas=None):
        self.pods = {p["metadata"]["name"]: p for p in pods}
        self.replicas = len(pods) if replicas is None else replicas
        self.calls: list[list[str]] = []

    def __call__(self, args):
        args = list(args)
        self.calls.append(args)
        assert args[:2] == ["-n", "llm-fleet"]
        verb, rest = args[2], args[3:]
        if verb == "get" and rest[0] == "pods":
            return json.dumps({"items": list(self.pods.values())})
        if verb == "get" and rest[0] == "deployment":
            return str(self.replicas)
        if verb == "scale":
            cur = int(next(a for a in rest if a.startswith("--current-replicas="))
                      .split("=")[1])
            if cur != self.replicas:
                raise KubectlError("precondition failed")
            self.replicas = int(next(a for a in rest if a.startswith("--replicas="))
                                .split("=")[1])
            return "scaled"
        if verb == "annotate":
            name = rest[1]
            if name not in self.pods:
                raise KubectlError("NotFound")
            k, v = rest[-1].split("=")
            self.pods[name]["metadata"]["annotations"][k] = v
            return "annotated"
        raise AssertionError(f"unexpected kubectl {args}")

    def verbs(self):
        return [c[2] for c in self.calls]


def make(fake, **kw):
    return KubernetesOrchestrator("mock-replica", "app=mock-replica", namespace="llm-fleet",
                                  port=8000, max_replicas=kw.pop("max_replicas", 4),
                                  run=fake, **kw)


# -- state mapping -------------------------------------------------------------


@pytest.mark.parametrize("p,state", [
    (pod("a"), ReplicaState.READY),
    (pod("a", ready=False), ReplicaState.STARTING),
    (pod("a", phase="Pending", ready=False, ip=None), ReplicaState.STARTING),
    (pod("a", deleting=True), ReplicaState.STOPPING),
    (pod("a", phase="Failed", ready=False), ReplicaState.FAILED),
    (pod("a", ready=False, waiting="CrashLoopBackOff"), ReplicaState.FAILED),
])
def test_pod_state_mapping(p, state):
    assert pod_state(p) is state


def test_poll_builds_replicas_from_pods_with_one_pods_call():
    fake = FakeKubectl([pod("r-a", ip="10.0.0.7"), pod("r-b", ready=False, ip="10.0.0.8"),
                        pod("r-c", deleting=True)], replicas=2)
    o = make(fake)
    o.poll()
    assert fake.verbs().count("get") == 2          # replicas once (first poll), pods once
    by = {r.replica_id: r for r in o.current()}
    assert set(by) == {"r-a", "r-b"}               # the terminating pod does not count
    assert by["r-a"].url == "http://10.0.0.7:8000"
    assert by["r-a"].state is ReplicaState.READY
    assert by["r-a"].cold_start_s == pytest.approx(5.0)
    assert by["r-b"].state is ReplicaState.STARTING
    o.poll()
    assert fake.verbs().count("get") == 3          # later polls: one call each


def test_ready_pod_without_ip_is_not_routable_yet():
    o = make(FakeKubectl([pod("r-a", ip=None)]))
    o.poll()
    assert o.current()[0].state is ReplicaState.STARTING


def test_satisfies_protocol():
    assert isinstance(make(FakeKubectl([])), ReplicaOrchestrator)


def test_from_env(monkeypatch):
    monkeypatch.setenv("FLEET_K8S_NAMESPACE", "ns")
    monkeypatch.setenv("FLEET_K8S_DEPLOYMENT", "dep")
    monkeypatch.setenv("FLEET_K8S_SELECTOR", "app=x")
    monkeypatch.setenv("FLEET_K8S_PORT", "9000")
    monkeypatch.setenv("FLEET_MAX", "6")
    o = KubernetesOrchestrator.from_env()
    assert (o.namespace, o.deployment, o.selector, o.port, o.capacity()) == \
        ("ns", "dep", "app=x", 9000, 6)


# -- start -----------------------------------------------------------------------


def test_start_increments_replicas_and_counts_a_placeholder():
    fake = FakeKubectl([pod("r-a")])
    o = make(fake)
    o.poll()
    info = o.start()
    assert fake.replicas == 2
    assert info.state is ReplicaState.STARTING
    assert len(o.current()) == 2                    # counted before the pod exists
    o.poll()                                        # pod not created yet: still counted
    assert len(o.current()) == 2
    fake.pods["r-b"] = pod("r-b", phase="Pending", ready=False, ip=None)
    o.poll()                                        # the real pod replaces the placeholder
    assert sorted(r.replica_id for r in o.current()) == ["r-a", "r-b"]


def test_start_refuses_beyond_capacity():
    fake = FakeKubectl([pod("r-a"), pod("r-b")])
    o = make(fake, max_replicas=2)
    o.poll()
    with pytest.raises(RuntimeError):
        o.start()
    assert fake.replicas == 2


def test_scale_is_compare_and_set():
    fake = FakeKubectl([pod("r-a")])
    o = make(fake)
    o.poll()
    o.start()
    scale = next(c for c in fake.calls if c[2] == "scale")
    assert "--current-replicas=1" in scale and "--replicas=2" in scale


# -- stop ------------------------------------------------------------------------


def test_stop_annotates_the_named_pod_before_scaling_down():
    fake = FakeKubectl([pod("r-a"), pod("r-b"), pod("r-c")])
    o = make(fake)
    o.poll()
    o.stop("r-b")
    verbs = fake.verbs()
    assert verbs.index("annotate") < verbs.index("scale")
    ann = next(c for c in fake.calls if c[2] == "annotate")
    assert ann[4] == "r-b" and f"{DELETION_COST}=-1000" in ann
    assert fake.pods["r-b"]["metadata"]["annotations"][DELETION_COST] == "-1000"
    assert DELETION_COST not in fake.pods["r-a"]["metadata"]["annotations"]
    assert fake.replicas == 2
    assert {r.replica_id for r in o.current()} == {"r-a", "r-c"}
    # Still STOPPING while Kubernetes terminates it, gone after.
    o.poll()
    assert "r-b" not in {r.replica_id for r in o.current()}
    del fake.pods["r-b"]
    o.poll()
    assert "r-b" not in o.pods and "r-b" not in o.stopping


def test_stop_twice_scales_down_once():
    fake = FakeKubectl([pod("r-a"), pod("r-b")])
    o = make(fake)
    o.poll()
    o.stop("r-b")
    o.stop("r-b")
    assert fake.replicas == 1


def test_stop_of_a_vanished_pod_still_scales_down():
    fake = FakeKubectl([pod("r-a"), pod("r-b")])
    o = make(fake)
    o.poll()
    del fake.pods["r-b"]                 # killed by hand; the ReplicaSet will replace it
    o.stop("r-b")
    assert fake.replicas == 1
    assert o.errors


def test_stop_placeholder_scales_down_without_annotation():
    fake = FakeKubectl([pod("r-a")])
    o = make(fake)
    o.poll()
    ph = o.start()
    o.stop(ph.replica_id)
    assert fake.replicas == 1
    assert "annotate" not in fake.verbs()
    assert [r.replica_id for r in o.current()] == ["r-a"]


def test_poll_failure_keeps_last_view():
    fake = FakeKubectl([pod("r-a")])
    o = make(fake)
    o.poll()

    def broken(args):
        raise KubectlError("connection refused")
    o.run = broken
    o.poll()
    assert [r.replica_id for r in o.current()] == ["r-a"]
    assert o.errors


# -- with the real controller --------------------------------------------------


def test_controller_drives_deployment_up_and_down():
    fake = FakeKubectl([pod("r-a")])
    o = make(fake)
    pool = ReplicaPool([], HealthConfig())
    ctl = FleetController(pool, o, Autoscaler(AutoscalerConfig(
        signal="static", min_replicas=2, max_replicas=4)))
    ctl.tick()
    assert "r-a" in pool                       # adopted READY pod
    assert fake.replicas == 2                  # static min 2 -> one start
    ctl.tick()
    assert fake.replicas == 2                  # placeholder counted: no double start
    fake.pods["r-b"] = pod("r-b", ip="10.0.0.2")
    ctl.tick()
    assert "r-b" in pool
    # Scale down to 1: drains the newest idle one, then annotates and scales it away.
    ctl.autoscaler = Autoscaler(AutoscalerConfig(signal="static", min_replicas=1,
                                                 max_replicas=1))
    ctl.tick()                                 # drain chosen
    ctl.tick()                                 # in-flight 0: stop
    assert fake.replicas == 1
    annotated = [n for n, p in fake.pods.items()
                 if p["metadata"]["annotations"].get(DELETION_COST) == "-1000"]
    assert len(annotated) == 1 and annotated[0] not in pool


def test_start_refuses_before_first_successful_poll():
    fake = FakeKubectl([pod("r-a")])
    o = make(fake)

    def broken(args):
        raise KubectlError("connection refused")
    o.run = broken
    o.poll()
    o.run = fake
    with pytest.raises(RuntimeError, match="blind"):
        o.start()
    assert fake.replicas == 1
