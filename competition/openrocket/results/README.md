# Measured results

Every number in `competition/submission.yaml` under `result` for the matched pairs comes from these files. The headline is the 65,536 set.

## `pairs-65536/` and `pairs/`: base Inkling-2-Mini against the submitted adapter

Two sets of three jobs, one job per sampling seed (1, 2, 3). In every job the base model and the adapter (GRPO step 55) run the same 25 tier 1 briefs at the same time with the same seed on every request, on vLLM servers of Halo's Inkling 2 image on B200s: one episode per brief, temperature 0.7, top-p 0.95, no episode token cap, the chat template's default thinking effort.

| Set | Tokens per turn | Servers per job | Episode time limit | Launched with |
|---|---|---|---|---|
| `pairs-65536/` | 65,536 | 2, one per side | 70 minutes | `sft_eval.py --pair --split --seed N --max-tokens 65536 --request-timeout 2400 --episode-timeout 4200` |
| `pairs/` | 32,768 | 1, shared by both sides | 60 minutes | `sft_eval.py --pair --seed N --episode-timeout 3600` |

Mean Quality, with the count of legal and safe designs out of 25 in brackets:

| Seed | Base, 65,536 | Adapter, 65,536 | Base, 32,768 | Adapter, 32,768 |
|---|---|---|---|---|
| 1 | 0.000 (0) | 0.241 (15) | 0.033 (3) | 0.206 (12) |
| 2 | 0.000 (0) | 0.294 (16) | 0.036 (1) | 0.281 (15) |
| 3 | 0.054 (5) | 0.272 (13) | 0.023 (2) | 0.251 (11) |
| Mean | 0.018 (1.7) | 0.269 (14.7) | 0.031 (2.0) | 0.246 (12.7) |

Each `seedN/` holds `summary.json` (settings, both sides' means and one row per episode), `trained.jsonl` and `base.jsonl` (every episode in full), and the two eval logs.

Most of the base model's episodes end without a design because one turn reaches the token limit while the model is still reasoning, and a cut turn ends the episode: 18, 18 and 13 of 25 at 65,536 tokens, and 18, 14 and 16 at 32,768. The adapter had 2, 1 and 2 such episodes at 65,536 and 6, 0 and 4 at 32,768. No request failed in any job.

## `sft-65536/`: the SFT adapter on the same seeds

The SFT step 100 adapter, which GRPO started from, on seeds 1, 2 and 3 with the settings of `pairs-65536/` and a server to itself. Launched with `sft_eval.py --run sft-q073-800 --step 100 --seed N --max-tokens 65536 --request-timeout 2400 --episode-timeout 4200`.

| Seed | SFT step 100: mean Quality | Legal and safe | GRPO step 55: mean Quality | Legal and safe |
|---|---|---|---|---|
| 1 | 0.313 | 16 | 0.241 | 15 |
| 2 | 0.185 | 11 | 0.294 | 16 |
| 3 | 0.278 | 13 | 0.272 | 13 |
| Mean | 0.259 | 13.3 | 0.269 | 14.7 |

The two adapters are not separated: each is ahead on one seed by more than the difference of the means.

## `mmlu/`: a check outside the task

`mmlu-1214-035814.json` holds one record per question for 1,010 MMLU test questions, answered zero-shot by the base model and the adapter on one server (temperature 0, seed 1, 4,096 tokens per answer; an answer cut at that limit counts as wrong). Launched with `training/sft_eval/mmlu_eval.py`.

| Subjects | Questions | Base | Adapter | Exact McNemar p |
|---|---|---|---|---|
| Physics (high school, college, conceptual) | 488 | 92.2% | 94.1% | 0.078 |
| Astronomy | 152 | 90.1% | 91.4% | 0.727 |
| Mathematics (college, high school) | 370 | 97.6% | 96.2% | 0.267 |
| All six | 1,010 | 93.9% | 94.5% | 0.441 |
