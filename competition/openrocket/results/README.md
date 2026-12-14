# Measured results

Every number in `competition/submission.yaml` under `result` for the matched pairs comes from these files.

## `pairs/`: base Inkling-2-Mini against the submitted adapter

Three jobs, one per sampling seed (1, 2, 3). In each job one vLLM server on one B200 holds the base model and the adapter (GRPO step 55) side by side, and both run the same 25 tier 1 briefs at the same time, with the same seed on every request, 32,768 tokens per turn, no episode token cap, temperature 0.7, top-p 0.95, the chat template's default thinking effort and a 60-minute limit per episode.

| Seed | Base: mean Quality | Base: legal and safe | Adapter: mean Quality | Adapter: legal and safe |
|---|---|---|---|---|
| 1 | 0.033 | 3 | 0.206 | 12 |
| 2 | 0.036 | 1 | 0.281 | 15 |
| 3 | 0.023 | 2 | 0.251 | 11 |
| Mean | 0.031 | 2.0 | 0.246 | 12.7 |

Each `seedN/` holds `summary.json` (settings, both sides' means and one row per episode), `trained.jsonl` and `base.jsonl` (every episode in full), and the two eval logs. Launched with `training/sft_eval/sft_eval.py --pair --seed N --episode-timeout 3600`.

Most of the base model's episodes end without a design because one turn reaches the 32,768-token limit while the model is still reasoning: 18, 14 and 17 of 25. The adapter had 7, 0 and 4 such episodes.

## `mmlu/`: a check outside the task

`mmlu-1214-035814.json` holds one record per question for 1,010 MMLU test questions, answered zero-shot by the base model and the adapter on one server (temperature 0, seed 1, 4,096 tokens per answer; an answer cut at that limit counts as wrong). Launched with `training/sft_eval/mmlu_eval.py`.

| Subjects | Questions | Base | Adapter | Exact McNemar p |
|---|---|---|---|---|
| Physics (high school, college, conceptual) | 488 | 92.2% | 94.1% | 0.078 |
| Astronomy | 152 | 90.1% | 91.4% | 0.727 |
| Mathematics (college, high school) | 370 | 97.6% | 96.2% | 0.267 |
| All six | 1,010 | 93.9% | 94.5% | 0.441 |
