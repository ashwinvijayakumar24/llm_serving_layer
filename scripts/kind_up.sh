#!/usr/bin/env bash
# Bring up the CPU fleet on a local kind cluster: cluster, image, manifests, rollout.
#   scripts/kind_up.sh            (idempotent; re-run after code changes)
#   scripts/kind_down.sh          deletes the cluster
# Router: http://127.0.0.1:30900 (NodePort mapped by deploy/kind-cluster.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=llm-fleet
IMAGE=llm-fleet:dev
NS=llm-fleet

if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  kind create cluster --config deploy/kind-cluster.yaml --wait 120s
fi
kubectl config use-context "kind-$CLUSTER" >/dev/null

docker build -f deploy/Dockerfile -t "$IMAGE" .
kind load docker-image "$IMAGE" --name "$CLUSTER"

kubectl apply -f deploy/kind/
# Same tag, new image: restart so pods pick up what was just loaded. The router
# is stopped while the replicas roll, because it owns mock-replica's
# .spec.replicas and would otherwise "scale down" the rollout's surge pod.
kubectl -n "$NS" scale deployment/fleet-router --replicas=0
kubectl -n "$NS" wait --for=delete pod -l app=fleet-router --timeout=60s || true
kubectl -n "$NS" scale deployment/mock-replica --replicas=1
kubectl -n "$NS" rollout restart deployment/mock-replica
kubectl -n "$NS" rollout status deployment/mock-replica --timeout=180s
kubectl -n "$NS" scale deployment/fleet-router --replicas=1
kubectl -n "$NS" rollout status deployment/fleet-router --timeout=180s

for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:30900/fleet >/dev/null 2>&1; then
    echo "router up: http://127.0.0.1:30900/fleet"
    kubectl -n "$NS" get pods -o wide
    exit 0
  fi
  sleep 1
done
echo "router did not answer on 127.0.0.1:30900" >&2
exit 1
