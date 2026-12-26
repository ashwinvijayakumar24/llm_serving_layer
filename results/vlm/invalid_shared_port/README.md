# Invalid runs: two jobs shared one port

Experiment jobs 17684246 (E4) and 17684248 (E6) ran on the same node at the
same time with the same server port. E6's servers could not bind and its
requests were answered by E4's server. Nothing in this folder may be quoted.
See `docs/vlm/FINDINGS.md` V-029.
