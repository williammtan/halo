# Generated training briefs (tier 3)

The 25 tier 1 briefs are the benchmark and never enter training. Training uses generated briefs. Each one is a variation of a tier 1 contest structure, is proven solvable by a saved witness design, and is calibrated so that Inkling-2-Mini sometimes succeeds on it.

## Pipeline

| Stage | Command | Output |
|---|---|---|
| 1. Sample | `python -m halo_integration.generate_briefs sample --n 3000 --seed 1 --out runs/gen-v2` | `candidates/` |
| 2. Probe | `python -m halo_integration.generate_briefs probe --dir runs/gen-v2 --workers 10` | `probed/`, `probe_log.jsonl` |
| 3. Prose | `python -m halo_integration.generate_briefs prose --dir runs/gen-v2` | `final/`, `prose_log.jsonl` |
| 4. Calibrate | Inkling at low effort, 4 then 8 samples per brief | kept IDs |
| 5. Witness | `python -m halo_integration.witness_search --briefs-dir runs/gen-v2/final --stop-quality 0.85` | `witnesses/` |
| 6. Teacher rollouts | `evals/halo/train-rollouts/drive.sh runs/gen-v2` (Inkling-2-Small at high effort, in waves) | `inkling-small-high/` |
| 7. SFT dataset | `python -m halo_integration.build_sft_dataset --run runs/gen-v2/inkling-small-high --briefs runs/gen-v2/final --out ...` | `train.jsonl`, `val.jsonl`, `lengths.jsonl` |

Every stage skips briefs it has already written, so an interrupted run can be resumed.

The first training set, `gen-v2-train2k` (1,765 briefs from seed 2), is in [`data/gen-v2-train2k/`](../data/gen-v2-train2k/). [SFT_DATA.md](SFT_DATA.md) records its generation, the 4,666 teacher rollouts on it and the SFT dataset built from them, with every metric collected.

### Stage details

- **Sample** (`openrocket_env/briefs/generate.py`):
  - Draws an archetype by weight: school egg-lofting 30%, university high-power 25%, club target altitude 25%, sporting-code precision 20%.
  - Fills the brief from the ranges in `openrocket_env/constants/generate.py`. These come from the tier 1 briefs and the limits that recur across rule books (`docs/METRIC_PROPOSAL.md`, Appendix B).
  - Motor allow-lists name only motors in OpenRocket 24.12's catalog with an ejection delay a design can ask for.
  - The draw is deterministic: a candidate depends only on the generator version, the seed and its index.
- **Probe:**
  - Flies the witness search's lean starting design with up to 40 of the brief's motors, in every wind condition.
  - Draws the target as 55–95% of a legal probe's apogee, inside the archetype's range. Ballast and drag can only lower an apogee, so the target is reachable.
  - A candidate with no legal probe in range is dropped.
  - Takes about 100 s per brief on average with 10 workers on a 10-core Mac, so about 8 hours for 3,000 candidates.
- **Prose:**
  - Claude Sonnet 5.5, through the Message Batches API, rewrites each mission sentence from the brief's facts.
  - A checker refuses a mission that omits the altitude goal, changes a number, mentions a payload the brief does not have, or adds a requirement the environment does not check: flight time, egg survival, points, penalties.
  - A refused mission is retried once, then the template mission is kept.
  - Every request and reply is logged in `prose_log.jsonl`.
  - `--no-llm-prose` keeps the template missions.
  - Needs the `prose` extra and Anthropic credentials. Without them, `prose-export` writes request files for agents and `prose-import` checks their replies.

## What a generated brief contains

- **`brief_id`:** `gen-s<seed>-<index>`. The prefix can never collide with a tier 1 ID.
- **`tier`:** 3.
- **`source.verification`:** `unverified`.
- **`notes`:** records the generator version, seed, index, archetype and target range.
- **`not_modelled`:** empty.
- **Mission:** states only what is checked or scored.

## Decontamination

A candidate is dropped when it matches a tier 1 brief on all of these:
- family
- objective kind
- payload kind and count
- target within 10%
- total impulse cap within 10%

The check runs after sampling and again after the probe moves the target.

## Using generated briefs with the tools

The design tools (`validate_design`, `submit_design`, `get_brief`) look in tier 1 and then in the folders named by `OPENROCKET_EXTRA_BRIEF_DIRS`. Only where a brief is found changes; no tool reply does. The settings that pass the folder along:

- **Halo:** the `extra_brief_dirs` env kwarg on `openrocket_competition`.
- **CLI:** `--briefs-dir`.
- **Witness search:** `--briefs-dir`.
