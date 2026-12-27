# Runs in which the server ran out of GPU memory

Jobs 17738103 (E2) and 17738104 (E4), commit `e4845cf`, before the encode-ahead
bound existed. At 12 requests per second with half or all requests carrying a
new image, the server's engine stopped with "CUDA out of memory" inside the
image encoder, and every later request got HTTP 503.

- `E2/`: `img50_r12` is the point during which the engine died (1,093 of 2,129
  requests completed). `img100_r1` ran against the dead server: 0 completed.
  The server log holds the traceback.
- `E4/`: the engine died during `budget2g_hit0_r12`. `budget2g_hit50_r2` and
  `budget2g_hit95_r2` then ran against the dead server. The `budget64m` points
  used a fresh server and are real measurements, but the whole experiment is
  rerun so that all its points come from the fixed server.

The points written before the engine died are real measurements of the old
server. Cause and fix: `docs/vlm/FINDINGS.md` V-036.
