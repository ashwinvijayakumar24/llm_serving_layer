# First load runs: 60-second windows, rates too low

E2 and E3 as first run (jobs 17684244 and 17684245). The requests all
completed and the numbers are real, but most points fail the steady-state
check because a 60-second window at 1 to 4 requests per second holds too few
arrivals, and no image mix reached saturation. Superseded by the reruns in
`results/vlm/E2` and `results/vlm/E3`. See `docs/vlm/FINDINGS.md` V-030.
