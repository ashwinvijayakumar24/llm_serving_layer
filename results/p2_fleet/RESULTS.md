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

## Routing crossover sweep (H200, job 17082799, `routing/NVIDIA_H200_x4_slots0000/`)

**Setup.** 4 Llama 3.2 1B replicas share ONE H200 (slots 0,0,0,0), each with a
1,024-block (16,384-token) KV pool. The workload is shared-prefix traffic: 1,024
generator tokens of prefix (3.0 model tokens per generator token, measured with
the tokenizer), Zipf popularity s = 0.6, 32 output tokens. The working-set ratio
is the total size of the distinct prefixes divided by one replica's KV pool.
Ratio 1 means the hot set fits in exactly one replica, so a router must
partition it to keep it cached. Every (ratio, policy) arm runs on fresh
replicas. Open loop at 6/12/24 req/s, 60 s windows; SLO is 1,000 ms TTFT and
100 ms ITL.

**SLO attainment** (TTFT p99 in ms in brackets; `*` = the driver flagged the
window as not steady state, so read its percentiles as a ramp):

| Ratio | Load | least_outstanding | prefix_aware | consistent_hash | bounded_load_hash | load_scored |
|---|---|---|---|---|---|---|
| 0.25 | 12 | 99.9% (207) | 100% (159) | 100% (140*) | 100% (207) | 100% (658*) |
| 0.25 | 24 | 82.6% (373*) | 79.9% (280*) | 99.3% (411) | 84.2% (263) | **100% (213)** |
| 1 | 12 | 97.7% (386*) | 100% (351) | 100% (182*) | 99.6% (318*) | 100% (212*) |
| 1 | 24 | 17.0% (1169) | 6.2% (835) | **99.5% (309)** | 88.8% (410) | 81.4% (302) |
| 4 | 12 | 67.6% (734*) | 96.7% (952*) | 96.3% (1301) | 95.8% (838*) | **98.7% (393*)** |
| 4 | 24 | 0% | 0% | 10.1% | 7.8% | **20.4% (1884)** |
| 8 | 12 | 66.6% (964*) | 66.0% (1633) | **88.8% (900*)** | 83.1% (909*) | 85.3% (1731*) |
| 8 | 24 | 0% | 0% | 5.9% | 1.2% | 0.6% |

At 6 req/s every policy attains 100% at every ratio (in the JSONs).

**Findings.**

1. **Cache-blind balancing collapses first.** least_outstanding (B5) falls to 17%
   at ratio 1 / 24 req/s and to 67% at ratio 4 / 12 req/s. A load-blind,
   cache-blind router makes every replica cache a random slice of the prefixes,
   so all four miss.
2. **Pure greedy affinity is not the fix.** prefix_aware does worse than B5 at
   ratio 1 / 24 req/s (6.2% vs 17%): it hot-spots the popular prefixes on one
   replica. This is the "affinity vs load balance" conflict the plan predicted
   above the knee.
3. **Partitioning wins when the working set is about one pool.** consistent_hash
   holds 99.5% at ratio 1 / 24 req/s, where every other policy drops. With
   s = 0.6 the popularity is flat enough that a hash partition is nearly
   balanced, and each prefix is cached on exactly one replica.
4. **Load-aware scoring wins when the working set exceeds the fleet's cache.**
   load_scored is best at ratio 0.25 / 24, ratio 4 / 12 and ratio 4 / 24. When
   the cache cannot hold everything, avoiding queues matters more than hits.
5. **The bounded-load hash sits between the two.** It never wins outright, but
   it is never the worst cache-aware policy. ε = 0.25 spills before the pure
   hash would overload.

**Caveats.** The 4 replicas share one GPU. Their compute is not independent:
one replica's prefill slows the others. A one-GPU-per-replica rerun
(`SLOTS=0,1,2,3` on 4×L40S) is the stronger version of this table. The QOS was
`embers` (preemptible), so the driver marks every cell non-publishable; the
job itself completed all 60 cells before it was preempted.

## Autoscaling comparison (H200, job 17082859, `autoscale/NVIDIA_H200_slots0000/`)

**Setup.** A fleet router (load_scored) whose ProcessOrchestrator starts REAL
Llama 3.2 1B replica processes, up to 4 slots on one H200. The load profile is
a compressed day over 510 s: 1 req/s quiet, a ramp to 12, a 120 s plateau at
12, quiet at 2, a 60 s step spike to 20, and quiet at 1. There are 3,446
requests per arm (identical arrival times), ~1.3k-token prompts on 4 shared
system prompts, and 128 output tokens. A request meets the SLO if it succeeds
with TTFT ≤ 1,000 ms; a rejected request is a miss. "Replica-seconds" is the
integral of live replicas, including STARTING and draining ones. $/M is at a
notional $2/replica-hour.

| Arm | SLO attainment | Rejected | TTFT p99 (served) | Replica-s | $/M output tok | Peak replicas |
|---|---|---|---|---|---|---|
| static_min (1) | 74.9% | 866 | 219 ms | 540 | 1.05 | 1 |
| static_max (4) | 83.8% | 115 (503) | 2,537 ms | 2,160 | 3.26 | 4 |
| rate (target 5 rps/replica) | **96.1%** | 31 | 1,427 ms | 1,388 | 2.05 | 4 (+1 draining) |
| queue (target 2 waiting) | 80.5% | 652 | 923 ms | 615 | 1.11 | 3 |
| kv (target 0.5 utilization) | 80.8% | 371 | 3,041 ms | 1,902 | 3.12 | 4 |

**Findings.**

1. **The arrival-rate signal wins on both axes.** It reaches 96.1% attainment
   using 64% of static_max's replica-seconds; static_max reaches only 83.8%.
   With 4 processes on one GPU, extra replicas contend for compute. Holding
   all 4 the whole time hurts latency (p99 2.5 s) as well as cost.
2. **The queue signal is blinded by load shedding.** Every failure in the
   queue arm is a 429. Each replica caps its waiting queue and rejects the
   overflow, so the queue depth the autoscaler sees never rises far above the
   cap. It scaled up only once (peak 3) while 652 requests were turned away.
   A queue-depth autoscaler needs the rejection rate as part of its signal;
   that is the fix, not a different target.
3. **The KV-utilization signal reacts late and cold starts are slow under
   load.** Its three scale-ups took 129–143 s from process start to healthy,
   against 11–12 s for the rate arm's. They started while the GPU was
   saturated by the running replica, so weight loading and warm-up competed
   with serving.
4. **Every rejection happened in the ramp and plateau (t = 100–390 s), none in
   the spike** (spike attainment 100% in every arm). The 60 s spike follows a
   quiet period, so queues start empty and never reach the shedding cap. The
   spike in this profile is too short to separate the arms; the plateau is
   what separates them.

**Caveats.** All replicas share one GPU, so replica-seconds are not GPU-seconds.
Scaling here adds processes, not GPUs. The rate target (5 rps per replica) was
set from the eager 1B capacity, not tuned per arm. A queue arm with
rejection-aware scaling is the obvious next arm.

## Kubernetes orchestrator on a local kind cluster (`kind_checks.json`)

**What this is.** A mechanics check, not performance data. kind runs a
Kubernetes cluster inside Docker on a laptop. The fleet router runs in a pod,
and `serving/fleet/k8s_orch.py` (KubernetesOrchestrator) scales a Deployment of
CPU mock replicas by writing its `.spec.replicas`. It is the same autoscaler
and controller code as the PACE process fleet: the sha256 of
`autoscaler.py`, `controller.py` and `k8s_orch.py` inside the router pod match
the commit. Cluster v1.34; queue signal, target 2, 1–4 replicas; the mock
saturates at about 8 streams per replica. Reproduce with `scripts/kind_up.sh`
and `scripts/kind_checks.py`.

| Check | Result |
|---|---|
| Scale-up under a 12 req/s burst | 1 → 4 replicas; first decision 2.3 s after the burst began; every new pod admitted by the router after its readiness check |
| Scale-down | back to 1; each victim drained by the controller first, then given pod-deletion-cost −1000 so Kubernetes deleted exactly those pods; 480/480 requests complete, 0 streams cut |
| Pod deleted under load (51 streams open) | router quarantined it when the orchestrator reported it gone, and admitted the replacement pod; 600/600 requests complete |
| Replica process SIGKILLed under load | detected through the in-flight failure; 593/600 complete; **7 streams cut** mid-generation |
| Same code as the repo | pass |

**Findings.** Planned scale-down is lossless: drain first, then delete exactly
the drained pod. An unplanned crash cuts the streams that were on the dead
process (7 here, each after 4–61 tokens). The router cannot resume a stream
whose tokens were already sent, because the client has seen them. Resuming
would need the replica's KV or a token-exact replay on another replica, which
this project does not do. KEDA was not run: the router already owns
`.spec.replicas`, and a ScaledObject on the same Deployment would be a second
controller writing the same field.

## Autoscaling rerun with `queue_shed` (H200, job 17158142, `autoscale/NVIDIA_H200_slots0000/run_17158142/`)

Same setup and load profile as job 17082859 above (4 slots on one H200, real
Llama 3.2 1B replicas, 3,446 requests, SLO 1,000 ms TTFT, a rejection is a
miss). All six arms ran on one node on one day. The new arm, `queue_shed`,
adds the router's rejection rate (smoothed over ~3 s) to the waiting count,
so one rejection per second counts as one waiting request.

| Arm | SLO attainment | Rejected | TTFT p99 (served) | Replica-s | $/M output tok | Job 17082859 attainment |
|---|---|---|---|---|---|---|
| static_min (1) | 76.8% | 798 | 219 ms | 540 | 1.01 | 74.9% |
| static_max (4) | 80.4% | 126 | 2,527 ms | 2,159 | 3.22 | 83.8% |
| rate (5 rps/replica) | 89.2% | 41 | 3,299 ms | 1,386 | 2.02 | 96.1% |
| queue (2 waiting) | 83.4% | 535 | 1,067 ms | 644 | 1.10 | 80.5% |
| **queue_shed** (2 waiting) | **91.9%** | 260 | **834 ms** | 1,093 | 1.70 | (new) |
| kv (0.5 utilization) | 90.9% | 26 | 3,126 ms | 1,859 | 2.69 | 80.8% |

**Findings.**

1. **Counting rejections fixes the queue signal's blind spot.** On the same
   target, `queue_shed` rejected half as many requests as `queue` (260 against
   535) and reached 91.9% against 83.4%. It scaled up three times, to four
   replicas at the peak, where `queue` stopped at three.
2. **It is the best arm in this run, and the cheapest of the good ones.** Its
   attainment is the highest, its served p99 (834 ms) is the only one among the
   adaptive arms under the SLO, and it used 79% of `rate`'s replica-seconds and
   51% of `static_max`'s.
3. **Run-to-run variation is large, so the ranking above the top two is not
   settled.** The `rate` arm, identical in both runs, went from 96.1% to 89.2%.
   A difference of a few points between arms is inside that spread. The gap
   between `queue_shed` and `queue` (8.5 points, half the rejections) is
   larger than it, but one run per arm is still one run.
4. **The earlier `kv` result was mostly slow cold starts.** In job 17082859
   three of its scale-ups took 129–143 s; here all took 10–11 s, and `kv`
   rose from 80.8% to 90.9%. Its rejections fell from 371 to 26. What still
   hurts it is latency, not rejections: it holds more replicas on a shared GPU
   (1,859 replica-seconds), so served p99 is 3.1 s.
5. **The 60 s scale-down window is short for this profile.** `queue_shed`
   dropped a replica in the middle of the plateau (t ≈ 390 s, "window max 2 <
   3"), then had to add three at once 60 s later. A longer window would trade
   a few replica-seconds for fewer rejections.

`max_replicas` in these JSONs counts replica processes in the timeline,
including ones still shutting down, so it can exceed the 4 slots. Live
replicas never exceeded 4.

## Mock replica fit (H200, job 17159263, `mock_fit/NVIDIA_H200/`)

**What this is.** `scripts/fit_mock.py` sends one request at a time to an
unloaded server, at six prompt lengths (5 repeats each, fresh random text so
nothing hits the prefix cache), and fits time to first token (TTFT) as a
straight line in prompt tokens. The real server was Llama 3.2 1B on one H200
with CUDA-graph decode, the configuration the mock's decode defaults came from.
The mock then ran on the same node with the fitted prefill value.

| | Fixed part of TTFT | Prefill per token | Time per output token, batch 1 |
|---|---|---|---|
| Real replica | 20.1 ms | 0.0196 ms (R² 0.989) | 2.72 ms |
| Mock, fitted prefill only | 2.6 ms | 0.0208 ms | 3.08 ms |

**Findings.**

1. **The placeholder prefill coefficient was already right** (0.02 against a
   fitted 0.0196 ms per token).
2. **The mock was missing a fixed cost per request.** The real server spends
   about 17.5 ms before prefill starts (HTTP, tokenisation, admission). Without
   it the mock's TTFT was 72% low at 190 tokens, 36% low at 1,200 and 6% low
   at 7,000. The mock now has `request_overhead_ms` = 17.5 (commit after
   b08c89b).
3. **Re-measured on the laptop with the new term,** the mock sits 10–15% above
   the real line at every length, and its per-token time is 28% high. The
   laptop's event loop is slower than a PACE node's, so this residual is
   machine-dependent; on the PACE node the mock's per-token time was 13% high.

The mock is still a mechanics tool for the Kubernetes demo. This fit makes its
timing plausible; it does not make it a source of performance numbers.

## Routing sweep with one GPU per replica (4×L40S, job 17158146, `routing/NVIDIA_L40S_x4_slots0123/`)

**Result: with a whole GPU each, four replicas have so much headroom at
6–24 req/s that the routing policy barely matters.** Every policy meets the SLO
for at least 97.5% of requests in every cell except the largest working set at
the highest load. The dramatic spread in the H200 table above came from four
replicas competing for one GPU's compute, which put the fleet near saturation,
where a cache miss pushes a replica over the edge.

Same workload, SLO, ratios, policies and loads as job 17082799; only the GPU
layout differs (`SLOTS=0,1,2,3`). All 60 cells completed; Slurm recorded the
job as preempted during its epilogue, after the log printed "p2_routing done".

**SLO attainment at 24 req/s** (TTFT p50/p99 in ms). At 6 and 12 req/s every
cell is 100%; at ratios 0.25 and 1 every cell is 100% at every load.

| Ratio | least_outstanding | prefix_aware | consistent_hash | bounded_load_hash | load_scored |
|---|---|---|---|---|---|
| 1 | 100% (104/296) | 100% (107/285) | 100% (113/**198**) | 100% (103/210) | 100% (110/**177**) |
| 4 | 99.9% (211/716) | 99.9% (153/853) | 97.5% (124/1299) | 99.9% (149/720) | 99.9% (115/561) |
| 8 | 99.9% (248/782) | **100%** (234/750) | 85.9% (262/2142) | 99.6% (227/761) | 86.3% (264/1682) |

**Findings.**

1. **The H200 result was a saturation result.** On the shared H200 at ratio 1 /
   24 req/s, least_outstanding met the SLO for 17% of requests and
   consistent_hash for 99.5%. With dedicated GPUs both reach 100%. Cache
   locality decides the outcome only when the fleet is close to its capacity.
2. **Below saturation, cache-aware routing still shows up in the tail.** At
   ratio 1, consistent_hash and load_scored cut TTFT p99 by 33–40% against
   least_outstanding (198 and 177 ms against 296 ms), with the same medians.
3. **Hashing degrades first when the working set is large.** At ratio 8 /
   24 req/s, consistent_hash fell to 85.9% with a 2.1 s p99, while the
   cache-blind and greedy policies held ~100%. With 43 prefixes, the hash
   partition is uneven enough to overload one replica. bounded_load_hash, which
   spills to another replica past a load bound, avoids this (99.6%).
4. **load_scored also lost at ratio 8 / 24 (86.3%),** the opposite of its
   H200 result. One run per cell, so treat this as a lead to recheck, not a
   finding about the policy.

**What this means.** The routing conclusion needs a condition attached:
choose a cache-aware policy by working-set size *when the fleet is near
saturation*; with headroom, any policy works and cache awareness only trims
the tail. A follow-up at 48 and 96 req/s on the same layout finds where four
dedicated GPUs saturate and whether the H200 crossover reappears there.

## Routing at saturation, one GPU per replica (4×L40S, job 17180155, `routing/NVIDIA_L40S_x4_slots0123/run_17180155/`)

**Result: at 48 req/s the four dedicated GPUs saturate, and the bounded-load
hash is the only policy that holds.** At ratio 1 it met the SLO for 100% of
requests while the others fell to 9–88%. At 96 req/s every policy collapses
(0.2–4.3%), so that load is past what any routing can rescue.

Same setup as job 17158146, ratios 1, 4 and 8, loads 48 and 96 req/s.

**SLO attainment at 48 req/s** (TTFT p50/p99 in ms; goodput in req/s):

| Ratio | least_outstanding | prefix_aware | consistent_hash | bounded_load_hash | load_scored |
|---|---|---|---|---|---|
| 1 | 81.1% (584/1780) 38.0 | 57.6% (847/1725) 26.9 | 87.8% (621/1400) 41.1 | **100% (126/462) 46.8** | 9.0% (3058/5988) 4.2 |
| 4 | 14.7% (2200/4511) 6.9 | 13.4% (2405/4671) 6.3 | 18.3% (2259/4280) 8.6 | **20.9% (1698/4751) 9.8** | 3.6% (4995/10156) 1.7 |
| 8 | 11.1% (2516/6117) 5.2 | 11.5% (2561/5064) 5.4 | 12.6% (2782/6548) 5.9 | **13.5% (2350/5298) 6.3** | 4.9% (5190/10379) 2.3 |

**Findings.**

1. **Near saturation, the H200 pattern returns, with one change.** Cache-blind
   routing (81%) and greedy affinity (58%) lose to partitioning, as on the
   shared H200. But the winner is now the bounded-load hash, not the pure hash:
   it keeps the partition's cache hits and spills a request elsewhere once a
   replica is 25% above the average load. Its TTFT p50 is 126 ms against
   584–847 ms for the others.
2. **Past the working-set size of one cache, nothing routes around it.** At
   ratios 4 and 8 every policy is between 11% and 21%. The bounded-load hash is
   still best, by a few points.
3. **load_scored collapses on dedicated GPUs** (9% at ratio 1), the opposite of
   its H200 result, where it was best at ratio 4. A likely cause, not yet
   tested: with its default weights (prefix bonus 2.0, queue penalty
   queue/8), a replica that recently served a prefix keeps winning until its
   queue is about 16 requests longer than the others', and the queue it sees is
   the replica's last report, not the live count. At 48 req/s the fleet holds
   only about 30 requests in flight in total, so one replica can take most of a
   popular prefix's traffic before the penalty bites. A rerun with a larger
   queue weight, or with the router's own in-flight count, would test this.

**What this means.** The routing recommendation is: a hash partition with a
load bound. On dedicated GPUs it was best or within half a point of best in
every cell below collapse, and it avoids both failure modes seen in these runs
(greedy hot-spots and an uneven hash). On the shared H200 it was not best: the
pure hash beat it at ratio 1 (99.5% against 88.8%). One run per cell.

## Pending (submitted 2026-12-14)

- The routing sweep with one GPU per replica: done (job 17158146, section
  above).
- A queue-signal arm that counts 429s as demand: done (job 17158142, section
  above).
- Mock-replica fidelity: done (job 17159263, section above). The first attempt,
  job 17158233, sent a 7,000-word prompt (~8,230 tokens) and got a 413 from the
  8,192-token cap.
