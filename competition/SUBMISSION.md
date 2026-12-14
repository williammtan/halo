# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal, baseten, openrouter, nebius
- Team lead: @gilad12-coder
- Team member: @williammtan
- Branch of the public fork that holds the final code: work

## What changed and why

Inkling-2-Mini learns to design a rocket from a contest brief: it looks up parts and rules through tool calls, submits a design, and OpenRocket 24.12 flies it. The environment, its eval, the data builders and the Modal launchers are in `competition/openrocket/`. Mini was first trained with Halo's SFT on 800 of Inkling-2-Small's best rollouts, then with Halo's environmental GRPO from that adapter at 64 episodes per step. The submitted model is the GRPO save after 55 steps: [williamhtan/Inkling-2-Mini-OpenRocket](https://huggingface.co/williamhtan/Inkling-2-Mini-OpenRocket), trained on [williamhtan/openrocket-rocket-design-training](https://huggingface.co/datasets/williamhtan/openrocket-rocket-design-training). Three Halo changes on this branch made the runs possible: Mini's routed-expert adapters are served through adapter sync, the activation kernel works at Mini's expert width, and a fused loss for Inkling 2 lets a 73,000-token row train on one B200.

## Result

Mean Quality over the 25 tier 1 briefs, a score from 0 to 1: 0.018 for the base model, 0.269 for the submitted model, each the mean of three matched pairs. Quality is 0 unless the design is legal and safe, then falls in a straight line from 1 at the target altitude to 0 at a 30% miss.

- Conditions: sampling seeds 1, 2 and 3. In each pair the base model and the adapter run the same 25 briefs at the same time with the same seed, each side on its own vLLM server on one B200: one episode per brief, temperature 0.7, top-p 0.95, 65,536 tokens per turn, no episode token cap, 70 minutes per episode.
- Per seed, base then ours: 0.000 and 0.241; 0.000 and 0.294; 0.054 and 0.272.
- A second set of three pairs at 32,768 tokens per turn, both sides on one server: 0.031 and 0.246. Per seed: 0.033 and 0.206; 0.036 and 0.281; 0.023 and 0.251.
- Checkpoint selected among seven saves scored on the eval set; one pass each. Those single passes are listed under `result.points` in the manifest: 0.270 for SFT step 100 and 0.299 for GRPO step 55, beside 0.137 for the base model through OpenRouter.
- Tight limits (16,384 tokens per turn, 61,384 per episode) on an H200: SFT step 100 0.206, GRPO step 55 0.266.

## How to reproduce

```bash
cd competition/openrocket/training/sft_eval && HALO_DIR=$(git rev-parse --show-toplevel) HALO_MODAL_GPU=B200 uvx modal run sft_eval.py --run grpo-0f251d --step 55 --workers 25 --checkpoint-dir /mnt/halo/runs/1213-053253-0f251d/output/checkpoint-55 --pair --split --seed 1 --max-tokens 65536 --request-timeout 2400 --episode-timeout 4200
```

Two B200s on Modal, about 45 minutes for one seed; `--pair --split` scores the base model in the same job on a server of its own. The logs and episodes of both sets of pairs are in [results](openrocket/results/README.md). The launcher needs the adapter on its Modal volume at the `--checkpoint-dir` path. [The folder's README](openrocket/README.md) has the SFT and GRPO commands and what a clean checkout needs.

## What it builds on

- [whitecircle/halo#363](https://github.com/whitecircle/halo/pull/363) by chasemetoyer, merged on Halo's main: the Inkling 2 vLLM image update, cherry-picked.
- [whitecircle/halo#407](https://github.com/whitecircle/halo/pull/407) by chasemetoyer, open: Inkling-2-Mini attention adapter sync with vLLM, cherry-picked.

## Limits

- On our servers most of the base model's episodes end without a design, because one turn reaches the token limit while it is still reasoning. Through OpenRouter, at the same 65,536 tokens and the provider's default effort, the base model scored 0.137; what makes the difference was not established.
- GRPO is not separated from SFT. On the same three seeds and settings the SFT adapter scored 0.313, 0.185 and 0.278, a mean of 0.259 against 0.269 for the submitted GRPO save. The pass the checkpoint was chosen on, 0.299, lies just above the range of the three seeds.
- The commands are Modal launchers. They do not run on the base commit and have no single-node path.
- The launchers install one patch at start-up that is not part of Halo: `training/sft/sft_files/deferred_messages.py`.
- Serving the adapter needs Halo's vLLM Inkling 2 image on a B200 or B300.
- The script that picked the 800 SFT rows was not saved; the rule and the chosen rows are in `competition/openrocket/data/gen-v2-train2k`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @williammtan, 2026-12-05
- Rules read and accepted by: @gilad12-coder, 2026-12-13
