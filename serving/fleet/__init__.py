"""
Phase 2: the fleet. Orchestration (what starts and stops replicas) is split
from policy (when to scale, where to route). The same `Autoscaler` drives a
`ProcessOrchestrator` on a Slurm GPU node and a `KubernetesOrchestrator` on a
cluster; that shared code path is what lets a policy measured on GPUs be the
one deployed on Kubernetes.
"""
