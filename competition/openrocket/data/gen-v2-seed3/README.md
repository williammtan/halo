# gen-v2-seed3: 1,091 generated training briefs for GRPO

A second draw of generated (tier 3) briefs, made on 2026-12-13 for the GRPO run. They come from the same generator and stages as [`gen-v2-train2k`](../gen-v2-train2k/README.md), with a different seed. [`docs/SYNTHETIC_BRIEFS.md`](../../docs/SYNTHETIC_BRIEFS.md) describes the pipeline.

- **`briefs/`:** the 1,091 final briefs, `gen-s3-0000` to `gen-s3-1199` with gaps. Generator `gen-v2`, seed 3, missions by Claude Sonnet 5.5.
  - Of the 1,200 draws, 109 were dropped as too close to a tier 1 brief: 60 at sampling and 49 after the probe set the target.
  - By contest type: 311 school egg, 295 university, 282 club, 203 sporting code.
- **`grpo-1028-selection.json`:** the 1,028 briefs chosen for the GRPO run, sampled with seed 0 in proportion to contest type (293, 278, 266, 191).
- **`probe_log.jsonl`:** one line per candidate: probes flown, legal probes, seconds, the result and the target in metres. It holds 1,111 of the 1,140 candidates; the lines for 29 briefs probed on a machine whose run was stopped early were not kept. Those briefs are in `briefs/`.
- **`prose_log.jsonl`:** one line per final brief: the prose model, the attempt, the mission and any checker problems (none).

No model has attempted these briefs. No near-duplicate check was run against `gen-v2-train2k`, including its 100 validation briefs.

Build the dataset Halo reads with `training/briefs/build_grpo_dataset.py`. These are training briefs only: the 25 tier 1 briefs are the benchmark and never enter training.
