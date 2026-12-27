# E6 first paired run: vLLM rejected the image-size points

E6 as run by job 17696622, both engines back to back on one L40S. Our arm is
complete. vLLM's four image-size points (`edge384` to `edge1536`) have 0 of 20
requests completed: vLLM 0.31 answers HTTP 400 to a request that sets
`mm_processor_kwargs` unless the server was started with
`--trust-request-mm-kwargs`. The text and 25%-image load points of both arms
are real measurements. Superseded by the rerun in `results/vlm/E6`, which adds
the flag and runs both engines again in one job. See `docs/vlm/FINDINGS.md`
V-032.
