# Teacher rollouts and the SFT dataset (gen-v2-train2k)

This is the first distillation dataset: Inkling-2-Small at high reasoning effort, run on 1,765 generated training briefs. Its best rollouts become the SFT set for Inkling-2-Mini. The record below covers what was run, with which settings, what it cost, and every metric collected. Tier 1 (the 25 benchmark briefs) appears nowhere in it.

| Step | What came out | Where it is |
|---|---|---|
| 1. Generate briefs | 1,765 briefs from 2,000 draws | [`data/gen-v2-train2k/`](../data/gen-v2-train2k/) |
| 2. Teacher rollouts | 4,666 rollouts: 3 per brief for 1,136 briefs, 2 for the other 629 | private HF dataset `williamhtan/openrocket-gen-v2-train2k`, `rollouts/` |
| 3. Measure lengths | rendered length of every rollout | same, `rollouts/inkling-2-small-high/lengths.jsonl` |
| 4. Build the SFT set | 2,024 rollouts with Quality > 0.5 and at most 73,000 tokens; 86.8M tokens | same, `sft/` |

The code is in the repo:
- [`halo_integration/generate_briefs.py`](../halo_integration/generate_briefs.py) generates the briefs.
- [`evals/halo/train-rollouts/`](../evals/halo/train-rollouts/) holds the rollout scripts and the metrics report.
- [`halo_integration/build_sft_dataset.py`](../halo_integration/build_sft_dataset.py) builds the SFT set.

Every table here comes from `summarize.py` and the builder's manifest:

```bash
PYTHONPATH=. python evals/halo/train-rollouts/summarize.py --run <rollouts dir> --briefs data/gen-v2-train2k/briefs \
    --gen runs/gen-v2-train2k --lengths <lengths.jsonl>
```

## 1. Generated briefs

Generator `gen-v2` with seed 2 (see [SYNTHETIC_BRIEFS.md](SYNTHETIC_BRIEFS.md)), run on Linux aarch64 (4 cores) on 2026-12-11:

```bash
python -m halo_integration.generate_briefs sample --n 2000 --seed 2 --out runs/gen-v2-train2k      # 06:37 UTC
python -m halo_integration.generate_briefs probe --dir runs/gen-v2-train2k --workers 4             # done 15:21 UTC
python -m halo_integration.generate_briefs prose-export --dir runs/gen-v2-train2k --batch-size 25  # repeated as briefs were probed
python -m halo_integration.generate_briefs prose-import --dir runs/gen-v2-train2k --model claude-sonnet-5-5
```

Claude Sonnet 5.5 subagents wrote the mission prose, through the request and reply files.

| Stage | Briefs | Dropped |
|---|---|---|
| Sampled | 2,000 | - |
| Candidates | 1,894 | 106 too close to a tier 1 brief at sampling |
| Probed | 1,765 | 129 too close to a tier 1 brief once the probe set the target |
| Final (mission prose) | 1,765 | 0 |

The 129 dropped after the probe were too close to these tier 1 briefs:
- `arc-2027` 28, `koshien-2026-final` 22, `ukroc-2027` 14
- `us-precision-payload-two-eggs-500m` 11, `battle-of-the-rockets-target-altitude` 11
- `fai-s2p-precision-payload` 9, `koshien-2026-qualifier-b` 9, `koshien-2026-qualifier-c` 6, `us-precision-payload-egg-300m` 6
- `tulsa-one-mile` 4, `nasa-sl-2027-college` 3, `euroc-2026-3000m` 3
- `nxrs-2026` 1, `us-precision-altitude-random` 1, `us-precision-payload-150m` 1

No candidate failed the probe itself.

| Family | Candidates | Final | Dropped at probe |
|---|---|---|---|
| Club | 495 | 479 | 16 |
| School egg | 554 | 475 | 79 |
| Sporting code | 367 | 339 | 28 |
| University | 478 | 472 | 6 |

- **School egg lost the most.** Many tier 1 briefs are egg-lofting events.
- **Probe:** 38.9 probe flights per brief on average. On average 93.8% of a brief's probes were legal (lowest 62.5%). It took 34.3 worker-hours.
- **Prose:** all 1,765 missions passed the mission checker on the first attempt.
- **What's in the repo:** [`data/gen-v2-train2k/`](../data/gen-v2-train2k/) holds the final briefs, `probe_log.jsonl` (every candidate's probe result, dropped ones included) and `prose_log.jsonl` (every mission request and reply).

## 2. Teacher rollouts

### Settings

| Setting | Value |
|---|---|
| Model | `thinkingmachines/Inkling-2-Small:primeintellect` through the Hugging Face router (`https://router.huggingface.co/v1`), key `HF_API_KEY` |
| Provider and price | Prime Intellect, fp4: $0.15/M input, $0.03/M cached input, $0.50/M output |
| Reasoning | `reasoning_effort: high`. `carry_reasoning: true`, so every turn sees all earlier reasoning. `--save_reasoning` keeps it in the trajectories |
| Sampling | temperature 0.7, top-p 0.95, up to 65,536 tokens per reply, no episode token cap (`episode_token_limit` 1,048,576) |
| Timeouts | 900 s per request, 7,200 s per episode |
| Grading | Baseten sandboxes (`grading_backend: baseten`), one sandbox per process. Success means Quality ≥ 0.85 |
| Concurrency | Chunks of 16 briefs. One process per chunk runs its 16 episodes at once, and at most 9 processes run together, so at most 144 episodes. Baseten allows 10 sandboxes per organization |
| Waves | Wave k gives each brief its k-th rollout, so every brief gets one rollout before any gets two |
| Budget | $150 available. `run.sh` starts no chunk once the estimate reaches $140, and `stop_at_spend.py` placed the stop marker at $137 |

Before this run:
- **Nebius Token Factory** was tried first. Its smoke test got no reply in 30 minutes.
- **Hugging Face's Prime Intellect route** was tested end to end on one brief, and the cost model was checked against it.

### How it ran (2026-12-11, UTC)

| Time | Event |
|---|---|
| 09:49 | `drive.sh` started while generation was still running. Every 5 minutes it started a pass of waves 1–2 over the full chunks, at most 3 passes at once. |
| 15:26 | Generation done: the final pass ran all 3 waves, including the last partial chunk. |
| 16:20 | `stop_at_spend.py` placed the stop marker at an estimated $137.15. Chunks already running finished. |
| 16:31 | Last result saved. |

- **Result:** 293 chunk runs over 111 chunks. Waves 1 and 2 covered all 1,765 briefs, and wave 3 covered 1,136.
- **Estimated spend: $141.80.** That is the output tokens × $0.50/M × 2.35 (`estimate_spend.py`). The 2.35 ratio covers new and cached input as well; it measured 2.19–2.32 on this route. Check the Hugging Face bill for the real figure.

### Outcomes

| Outcome | Episodes | Share |
|---|---|---|
| Completed (legal and safe) | 3,428 | 73.5% |
| Unsafe | 658 | 14.1% |
| Illegal | 465 | 10.0% |
| Rate limited (HTTP 429), no grade | 85 | 1.8% |
| No submission | 24 | 0.5% |
| Invalid design | 3 | 0.1% |
| Grader error (`worker_error`) | 2 | 0.0% |
| API error, no grade (bad JSON reply) | 1 | 0.0% |

- **Regrading:** 171 episodes were regraded locally with `regrade_worker_errors.py`, because their Baseten grading failed when leaked sandboxes filled the organization's quota. Their grades are in `*.regrade.jsonl` beside the raw files, which were never changed.
- **The 2 `worker_error` designs** crash the local grader too.

### Quality

Quality is 0 for any illegal or unsafe design, so each threshold also keeps only legal and safe designs.

| Threshold | Episodes | Share | Briefs with at least one | Share of briefs |
|---|---|---|---|---|
| Quality ≥ 0.3 | 2,687 | 57.6% | 1,446 | 81.9% |
| Quality > 0.5 | 2,165 | 46.4% | 1,295 | 73.4% |
| Quality ≥ 0.85 (success) | 648 | 13.9% | 538 | 30.5% |

| Family | Briefs | Episodes | Legal and safe | Quality ≥ 0.3 | Quality > 0.5 | Quality ≥ 0.85 | Mean Quality |
|---|---|---|---|---|---|---|---|
| Club | 479 | 1,258 | 89.6% | 77.7% | 67.8% | 27.7% | 0.586 |
| School egg | 475 | 1,254 | 70.2% | 44.6% | 31.3% | 4.6% | 0.309 |
| Sporting code | 339 | 907 | 84.8% | 68.8% | 52.5% | 9.7% | 0.469 |
| University | 472 | 1,247 | 52.3% | 42.2% | 35.6% | 12.3% | 0.308 |

- **Overall:** mean Quality is 0.415 over all 4,666 episodes.
- **Output tokens:** 120.7M in all. Over the episodes that report tokens, the mean is 26,344, the median 23,142 and the maximum 146,773.

### Problems found and fixed during the run

- **Baseten sandboxes outlived their processes and filled the organization's limit of 10.** Deleting at exit could hang until the request timeout, so grading failed. Fixed in #43: delete through Halo's exit path and use a 10-minute idle expiry. The affected episodes were regraded locally.
- **Rate limits:** 85 episodes hit HTTP 429 from the provider and were not retried. They stay in the data as ungraded.
- **The spend guard failed open.** A sample with empty stats made the estimate empty, which counted as under budget. `estimate_spend.py` now skips such samples, and `run.sh` stops if the estimate can't be made.
- **Throughput stalled between passes,** while a pass waited on its slowest chunk. Fixed by overlapping passes, which share slot and chunk locks.

## 3. Context lengths

Each rollout was rendered whole with the student's chat template, every turn's reasoning kept as the template keeps it, and counted with the Inkling-2-Mini tokenizer. The render includes the tool schema, the brief, the reasoning, the answers, the tool calls and the tool results. That makes each count the full SFT sequence length. 4,661 rollouts have messages; the other 5 died before their first reply.

| Set | Rollouts | Mean | Median | p90 | p99 | Max | > 32Ki | > 48Ki | > 64Ki | > 73k | > 96Ki | > 128Ki | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| All | 4,661 | 45.0k | 42.4k | 68.4k | 102.3k | 177.5k | 74.3% | 35.3% | 12.4% | 7.3% | 1.2% | 0.1% | 209.8M |
| Quality ≥ 0.3 | 2,687 | 45.1k | 42.5k | 66.8k | 96.1k | 177.5k | 76.8% | 33.9% | 10.9% | 6.2% | 0.8% | 0.1% | 121.3M |
| Quality > 0.5 | 2,165 | 45.7k | 43.0k | 67.2k | 96.5k | 177.5k | 78.2% | 35.1% | 11.1% | 6.5% | 0.8% | 0.1% | 98.9M |
| Quality ≥ 0.85 | 648 | 45.9k | 43.1k | 67.2k | 96.5k | 177.5k | 78.5% | 35.6% | 11.3% | 6.0% | 0.8% | 0.2% | 29.7M |
| Quality < 0.3 | 1,974 | 44.8k | 42.4k | 71.1k | 111.1k | 145.0k | 70.8% | 37.1% | 14.5% | 8.8% | 1.7% | 0.2% | 88.5M |
| Completed | 3,428 | 44.4k | 41.5k | 66.6k | 95.2k | 177.5k | 74.1% | 32.7% | 10.8% | 6.3% | 0.8% | 0.1% | 152.3M |
| Unsafe | 658 | 53.4k | 50.1k | 79.6k | 118.6k | 136.3k | 87.8% | 52.0% | 22.9% | 14.0% | 3.0% | 0.3% | 35.1M |
| Illegal | 465 | 44.0k | 41.7k | 66.7k | 112.8k | 145.0k | 68.6% | 35.3% | 11.2% | 6.2% | 1.5% | 0.2% | 20.4M |

- **Composition of the Quality ≥ 0.3 renders:**
  - reasoning 46% and tool results 35%;
  - the remaining 19% is the brief, tool schema, answers, tool calls and template tokens;
  - turns: median 13, 90th percentile 19, max 43.
- **Length barely predicts Quality, except at the long end.** Share of rollouts with Quality ≥ 0.3, by length:

  | Length | Rollouts | Quality ≥ 0.3 |
  |---|---|---|
  | Up to 32Ki | 1,200 | 52.0% |
  | 32–48Ki | 1,816 | 63.4% |
  | 48–64Ki | 1,066 | 58.2% |
  | 64–96Ki | 525 | 51.6% |
  | Over 96Ki | 54 | 38.9% |

- **Unsafe designs run longest,** with a median of 50.1k.
- **What a length cap keeps:** a 32Ki cap would keep only 23% of the Quality ≥ 0.3 rollouts. 64Ki keeps 89%, and 96Ki keeps 99%.

## 4. The SFT dataset (`q05-ctx73k`)

```bash
python -m halo_integration.build_sft_dataset --run <rollouts dir> --briefs data/gen-v2-train2k/briefs \
    --out runs/gen-v2-train2k/sft/q05-ctx73k --hf-out runs/gen-v2-train2k/sft/q05-ctx73k-hf
```

Run it in the Halo eval venv (`evals/halo/setup.sh`).

**Filter:** keep a rollout with Quality > 0.5 whose whole render is at most 73,000 tokens.
- That is 2,165 rollouts above the Quality line, of which 141 are too long. No rollout scores exactly 0.5.
- **Why 73,000:** Inkling-2-Mini SFT hit a CUDA fault at 81,920 tokens and NaN losses from about 87k, so 73,000 is the highest cap with no fault seen. Over-length rows are dropped, never truncated.

**Split:** 100 briefs are held out for validation, 25 per family (seed 0). Every rollout of a held-out brief goes to validation, so no brief has rollouts on both sides.

| Split | Rollouts | Briefs | Tokens | Model-turn tokens | Mean | Median | Max |
|---|---|---|---|---|---|---|---|
| Train | 1,851 | 1,143 | 79.2M | 44.0M | 42,812 | 41,678 | 72,782 |
| Validation | 173 | 100 | 7.6M | 4.2M | 43,688 | 43,146 | 72,867 |

- **Train by family:** club 776, sporting code 408, school egg 338, university 329.
- **Train rollouts per brief:** 577 briefs have 1, 424 have 2 and 142 have 3.
- **Validation by family:** club 47, sporting code 49, school egg 39, university 38.
- **Model-turn tokens** are the provider's completion counts: the tokens SFT trains on.

**Row format:**
- One row per rollout: `id`, `wave`, `sample_index`, `family`, `quality`, `status`, `n_tokens`, `completion_tokens`, `reasoning_effort` ("high"), `tools` and `messages`.
- Every assistant turn keeps its reasoning as `reasoning_content`. Tool messages keep `name` and `tool_call_id`, and each row ends with the result of its `submit_design` call.
- `train.jsonl` and `val.jsonl` store tool-call arguments as objects and `tools` as a list.
- The `datasets` folder (`q05-ctx73k-hf`, splits `train` and `validation`) stores both as JSON text, the form Halo's SFT loader reads. Arrow would otherwise merge the different tools' argument objects and pad them with nulls.
- Leave `reasoning_effort` unset when rendering: the template's default, 0.9, is what "high" maps to.

**Checks:**
- **Same render as Halo:** every row of both splits went through Halo's own `halo.data.pipeline.text_rows.tokenize_training_row` with `conversation_field="messages"` and `tools_field="tools"`, using the Inkling-2-Mini tokenizer. All 2,024 token counts equal `n_tokens`.
- **No tier 1 briefs:** every ID is `gen-s2-*`, and the decontamination check dropped 235 near copies of tier 1 briefs (step 1).
- **Unit tests:** [the builder's unit tests](../tests/halo/test_build_sft_dataset.py) covers the conversion, regrade override, filter boundaries, split and `datasets` folder.

## Hugging Face dataset

Private, under the account that owns `HF_API_KEY`: `williamhtan/openrocket-gen-v2-train2k`.

| Path | Contents |
|---|---|
| `briefs/`, `probe_log.jsonl`, `prose_log.jsonl` | the generated briefs, the same as `data/gen-v2-train2k/` |
| `rollouts/inkling-2-small-high/wave{1,2,3}/chunk-NNNN.jsonl` | every trajectory as Halo saved it: a meta line with the tools and settings, then one line per episode with messages, reasoning, stats and the grade |
| `rollouts/inkling-2-small-high/wave*/chunk-NNNN.regrade.jsonl` | local grades for episodes whose Baseten grading failed |
| `rollouts/inkling-2-small-high/chunks.jsonl` | which briefs each chunk holds |
| `rollouts/inkling-2-small-high/lengths.jsonl` | every episode's rendered length, reasoning and tool-result tokens, turns, status and Quality |
| `sft/q05-ctx73k/` | `train.jsonl`, `val.jsonl`, `tools.json`, `manifest.json` |
| `sft/q05-ctx73k-hf/` | the same rows as a `datasets` folder (train and validation) |

The per-process logs and the per-chunk result summaries stay on the machine that ran the job. They hold nothing the trajectories lack.
