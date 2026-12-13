# Phase 2 — fleet ($0 variant)

## Fleet mechanics on CPU (`smoke_cpu.json`)

**What this is:** a mechanics check with mock replicas on a laptop, run with `scripts/fleet_smoke.py`. Mock replicas are timing models, not models, so **nothing here is a performance number**.

**Setup:**
- The fleet router (`serving/fleet/app.py`) uses the `load_scored` policy, with `ProcessOrchestrator` running replicas on 4 slots.
- The autoscaler uses the `queue` signal with a target of 2 waiting requests per replica, min 1, max 4.
- Each mock replica is deliberately slow (20 ms base step, at most 8 sequences), so one replica saturates at about 8 concurrent streams.
- Load: 40 requests per second for 40 s, all streaming, then quiet.

**Result:**

| Check | Outcome |
|---|---|
| Requests completed | 1,600 / 1,600 |
| Scale-up | 1 → 4 replicas, 3 s after load began; the queue signal read 11.0 against a target of 2 |
| Cold start (process start to /health 200) | 0.5 s (a mock; a real 8B replica takes tens of seconds) |
| New replicas admitted | cold, with a ramped-in routing weight |
| Scale-down | 4 → 3 → 1 once the backlog cleared, each replica drained first |
| Streams cut by scale-down | 0 |

The fleet held 4 replicas for about 135 s rather than 40 s. The offered load was higher than 4 mock replicas can serve (each request takes about 2.3 s), so the backlog took that long to clear. The autoscaler correctly waited for it.

## Pending (GPU, PACE)

- The routing crossover sweep over working-set ratio, with real replicas.
- The autoscaling comparison (static-min, static-max, rate, queue and kv signals) on one trace.
- Real cold start: process start to first token for 1B and 8B.
- The mock-fidelity gap: the same trace against real and mock replicas.
