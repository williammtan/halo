# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal, baseten, openrouter, nebius
- Team lead: @williammtan
- Branch of the public fork that holds the final code: work

## What changed and why

Inkling-2-Mini learns to design a rocket from a contest brief: it looks up parts and rules through tool calls, submits a design, and OpenRocket 24.12 flies it. The environment, its eval, the data builders and the Modal launchers are in `competition/openrocket/`. Mini was first trained with Halo's SFT on 800 of Inkling-2-Small's best rollouts, then with Halo's environmental GRPO from that adapter at 64 episodes per step. The submitted model is the GRPO save after 55 steps: [williamhtan/Inkling-2-Mini-OpenRocket](https://huggingface.co/williamhtan/Inkling-2-Mini-OpenRocket), trained on [williamhtan/openrocket-rocket-design-training](https://huggingface.co/datasets/williamhtan/openrocket-rocket-design-training). Three Halo changes on this branch made the runs possible: Mini's routed-expert adapters are served through adapter sync, the activation kernel works at Mini's expert width, and a fused loss for Inkling 2 lets a 73,000-token row train on one B200.

## Result

Mean Quality over the 25 tier 1 briefs, a score from 0 to 1: 0.137 for the base model, 0.299 for the submitted model. Quality is 0 unless the design is legal and safe, then falls in a straight line from 1 at the target altitude to 0 at a 30% miss.

- Conditions: 25 briefs, one episode each, temperature 0.7, top-p 0.95, training seed 42, one pass per side. Ours ran on Halo's vLLM Inkling 2 image on one B200 with 32,768 tokens per turn and no episode cap. The baseline ran through OpenRouter (DeepInfra, fp4) at the provider's limits, so the two sides differ in server and limits.
- Step 55 was chosen after seven GRPO saves were scored on these same briefs. It is the best of those seven passes, whose mean is 0.269.
- SFT step 100: 0.270.
- GRPO steps 55, 60, 70, 80, 85, 90, 100: 0.299, 0.279, 0.257, 0.281, 0.243, 0.256, 0.268.
- GRPO step 128, the last save of the same run, at thinking effort 0.99 and 131,072 tokens per turn: 0.267.
- Tight limits (16,384 tokens per turn, 61,384 per episode) on an H200: SFT step 100 0.206, GRPO step 55 0.266.

## How to reproduce

```bash
cd competition/openrocket/training/sft_eval && HALO_DIR=$(git rev-parse --show-toplevel) HALO_MODAL_GPU=B200 uvx modal run sft_eval.py --run grpo-0f251d --step 55 --workers 25 --checkpoint-dir /mnt/halo/runs/1213-053253-0f251d/output/checkpoint-55
```

One B200 on Modal, about 35 minutes. The launcher needs the adapter on its Modal volume at the `--checkpoint-dir` path. [The folder's README](openrocket/README.md) has the SFT and GRPO commands and what a clean checkout needs.

## What it builds on

- [whitecircle/halo#363](https://github.com/whitecircle/halo/pull/363) by chasemetoyer, merged on Halo's main: the Inkling 2 vLLM image update, cherry-picked.
- [whitecircle/halo#407](https://github.com/whitecircle/halo/pull/407) by chasemetoyer, open: Inkling-2-Mini attention adapter sync with vLLM, cherry-picked.

## Limits

- One eval pass per model, not three. With 25 briefs, a difference under about 0.07 to 0.10 in mean Quality is noise, so GRPO is not separated from SFT.
- The commands are Modal launchers. They do not run on the base commit and have no single-node path.
- The launchers install one patch at start-up that is not part of Halo: `training/sft/sft_files/deferred_messages.py`.
- Serving the adapter needs Halo's vLLM Inkling 2 image on a B200 or B300.
- The script that picked the 800 SFT rows was not saved; the rule and the chosen rows are in `competition/openrocket/data/gen-v2-train2k`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @williammtan, 2026-12-05
