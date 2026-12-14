# gen-v2-train2k: 1,765 generated training briefs

The generated (tier 3) briefs behind the first distillation dataset. [docs/SFT_DATA.md](../../docs/SFT_DATA.md) says how they were made and what was run on them.

- **`briefs/`:** the 1,765 final briefs, `gen-s2-0000` to `gen-s2-1999` with gaps. Generator `gen-v2`, seed 2, missions by Claude Sonnet 5.5.
  - Of the 2,000 draws, 235 were dropped as too close to a tier 1 brief: 106 at sampling and 129 after the probe set the target.
  - The design tools read them with `--briefs-dir data/gen-v2-train2k/briefs`, or Halo's `extra_brief_dirs`.
- **`probe_log.jsonl`:** one line per candidate (1,894): probes flown, legal probes, seconds, the result (`probed` or `close_to_tier1: <tier 1 brief>`) and the target in metres.
- **`prose_log.jsonl`:** one line per final brief: the prose model, the attempt, the mission it wrote and any checker problems (none).

These are training briefs only. The 25 tier 1 briefs in `openrocket_env/data/briefs/` are the benchmark and never enter training.
