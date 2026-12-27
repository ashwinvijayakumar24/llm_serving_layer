# Runs that ran out of distinct images

With 150-second windows, a point that sends only new images at 8 or more
requests per second needs more than the 1,000 images in
`bench/vlm/manifest_coco.json`. The workload generator refuses to reuse an
image silently, so the run stopped with an error.

- `E4/`: job 17696621 stopped at `budget2g_hit0_r8`. The points before it are
  real measurements on the 1,000-image list.
- `job_17717902_e2_resubmit.out.txt`: the automatic continuation of E2 stopped
  at `img50_r12` for the same reason. The 17 E2 points finished before it are
  in `results/vlm/E2`.

Superseded by reruns that draw from all 5,000 COCO val2017 images
(`bench/vlm/manifest_coco_all.json`). See `docs/vlm/FINDINGS.md` V-032.
