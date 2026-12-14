# The OpenRocket rocket-design environment and its training, data and eval code

This folder holds the code behind the `ft-inkling` submission on `thinkingmachines/Inkling-2-Mini` (revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`). The model reads a rocket contest brief, designs a rocket through tool calls, and the OpenRocket 24.12 simulator flies the design and grades it.

The code was written in a separate repository and copied here as plain files. The launchers are kept as they ran. Nothing in this folder changes Halo's own code: the Halo changes the runs needed are ordinary commits on this branch.

## Where to look first

| To check | Open |
|---|---|
| The submission's fields and its one-page description | [submission.yaml](../submission.yaml), [SUBMISSION.md](../SUBMISSION.md) |
| The measured result, with logs and every episode | [results](results/README.md): the matched pairs of the base model against the submitted adapter at 65,536 and 32,768 tokens per turn, the SFT adapter on the same seeds, the other saves, and an MMLU check |
| The one command that scores a model | [Scoring a model](#scoring-a-model); the launcher is `training/sft_eval/sft_eval.py` |
| The recipe the submitted adapter was trained with | `training/grpo/grpo_files/recipe.yaml`, launched by `training/grpo/grpo_run.py`; the SFT recipe is the `RECIPE` string in `training/sft/sft_run.py` |
| The reward and the Quality metric | `openrocket_env/quality.py` and the adapter in `halo_integration/competition_env.py` |
| The eval set | `openrocket_env/data/briefs/tier1/`, 25 briefs, never trained on |
| The training data and how it was made | `data/`, [docs/SFT_DATA.md](docs/SFT_DATA.md), [docs/SYNTHETIC_BRIEFS.md](docs/SYNTHETIC_BRIEFS.md); the published copy is [williamhtan/openrocket-rocket-design-training](https://huggingface.co/datasets/williamhtan/openrocket-rocket-design-training) |
| The adapter | [williamhtan/Inkling-2-Mini-OpenRocket](https://huggingface.co/williamhtan/Inkling-2-Mini-OpenRocket) |
| The Halo changes | The commits on this branch before this folder was added: Mini's routed-expert adapters through adapter sync, the kernel fix at Mini's expert width, and the fused loss for Inkling 2 |

## Layout

| Path | What it is |
|---|---|
| `openrocket_env/` | The environment package: briefs, the design format, the OpenRocket simulator bridge, legality and safety checks, Quality and the training reward, the design tools (MCP servers) |
| `openrocket_env/data/briefs/tier1/` | The 25 tier 1 briefs. They are the eval set and never enter training |
| `halo_integration/` | The Halo side: the environment adapter (`competition_env.py`, `environment.py`), the eval entry point (`evaluate.py`), the episode token budget (`token_budget.py`), the brief generator (`generate_briefs.py`, `witness_search.py`), the dataset builders (`dataset_briefs.py`, `build_sft_dataset.py`), earlier recipes (`*.yaml`) and the first Modal launcher (`modal_loop/`) |
| `training/` | The Modal launchers for SFT, GRPO, the tier 1 eval, the brief probe and the model download |
| `results/` | The measured results the manifest reports: per-seed summaries, full episodes and eval logs, and the MMLU records |
| `evals/halo/` | The scripts that ran models through API providers: the teacher rollouts (`train-rollouts/`) and the benchmark runs (`run*.sh`), with the set-up script and the import shims they use off the Halo image |
| `data/gen-v2-train2k/` | The 1,765 generated briefs the teacher ran on, and the list of the 800 rollouts SFT used |
| `data/gen-v2-seed3/` | The 1,091 generated briefs drawn for GRPO, and the list of the 1,028 used |
| `docs/` | How the briefs and the SFT dataset were made, and the design JSON format |
| [halo-openrocket.Dockerfile](docker/halo-openrocket.Dockerfile) | Adds Java, the OpenRocket 24.12 jar and `orhelper` to a Halo image |
| [tests](tests/) | The environment's unit tests, its tests against a live OpenRocket and its tests against Halo |
| `pyproject.toml`, `requirements.txt` | The package metadata and its two runtime dependencies |
| `ruff.toml` | The lint settings this code was written under, so the repository's `ruff check .` reads this folder by them |

`openrocket_env` and `halo_integration` are imported as top-level packages, so this folder goes on `PYTHONPATH`.

## Pipeline

1. **Generate briefs.** `python -m halo_integration.generate_briefs sample`, then `probe`, then `prose` ([docs/SYNTHETIC_BRIEFS.md](docs/SYNTHETIC_BRIEFS.md)). A candidate too close to a tier 1 brief is dropped at sampling and again after the probe. The probe stage also ran on Modal CPUs (`training/briefs/modal_probe.py`).
2. **Teacher rollouts.** Inkling-2-Small at high reasoning effort on the generated briefs, through an API provider, graded in remote sandboxes: `evals/halo/train-rollouts/drive.sh` and `run.sh` ([docs/SFT_DATA.md](docs/SFT_DATA.md)).
3. **SFT dataset.** `python -m halo_integration.build_sft_dataset --run <rollouts> --briefs <briefs> --out <dir> --hf-out <datasets folder>`. The run then used one rollout per brief, the highest-Quality one, for the 800 briefs with the highest such Quality: [data/gen-v2-train2k/sft-q073-800-selection.json](data/gen-v2-train2k/sft-q073-800-selection.json).
4. **SFT** on that dataset with Halo's SFT script (`training/sft/`).
5. **GRPO** from the SFT adapter with Halo's environmental GRPO (`training/grpo/`), on a prompt dataset built by `training/briefs/build_grpo_dataset.py` from the seed-3 briefs.
6. **Eval** on the 25 tier 1 briefs through Halo's environment eval (`halo_integration/evaluate.py`, launched by `training/sft_eval/sft_eval.py`).

Quality is 0 unless the design is legal and safe; then it falls in a straight line from 1 at the target altitude to 0 at a 30% miss (`openrocket_env/quality.py`). A brief counts as solved at Quality 0.85 or more. The headline metric is mean Quality over the 25 tier 1 briefs, one episode each, where a brief with no graded design counts as 0.

## Commands as run

Every launcher is a Modal app and reads `HALO_DIR`, the Halo checkout it copies into the trainer image at `/workspace` and builds the vLLM server image from. Here that is the root of this repository. The launchers copy `openrocket_env/` and `halo_integration/` from this folder.

Model download, once per Modal workspace:

```bash
cd competition/openrocket/training
uvx modal run fetch_mini.py
```

SFT (run `sft-q073-800`: 4 B200s, 8 rollouts per step, 100 steps, LoRA rank 32 on attention and routed experts; the recipe is the `RECIPE` string in `sft/sft_run.py`):

```bash
cd competition/openrocket/training/sft
uvx modal volume put halo-rocket <datasets folder> sft/q073-800
HALO_DIR=<repository root> HALO_MODAL_GPU=B200 HALO_MODAL_CARDS=4 uvx modal run --detach sft_run.py \
    --name sft-q073-800 --dataset /mnt/halo/sft/q073-800 --max-steps 100 --accumulation 2 --interval 10 --no-evaluate
```

The run was stopped after step 70 and continued from `checkpoint-70` with `--resume`; `sft/resume_after_70.sh` is that script.

GRPO from SFT `checkpoint-100` (recipe: `grpo/grpo_files/recipe.yaml`, with the overrides `grpo_run.py` adds):

```bash
cd competition/openrocket/training/grpo
python ../briefs/build_grpo_dataset.py --briefs ../../data/gen-v2-seed3/briefs \
    --ids ../../data/gen-v2-seed3/grpo-1028-selection.json --out <dir>/grpo-briefs-s3-1028
uvx modal volume put halo-rocket <dir>/grpo-briefs-s3-1028 data/grpo-briefs-s3-1028
# CPU check: the recipe parses, the environment builds, the design tools find every training brief.
HALO_DIR=<repository root> HALO_MODAL_GPU= uvx modal run grpo_run.py::check --dataset grpo-briefs-s3-1028
HALO_DIR=<repository root> HALO_MODAL_GPU=B200 uvx modal run --detach grpo_run.py::go \
    --steps 60 --episodes 64 --group 8 --save 5 --budget-seconds 0 --dataset grpo-briefs-s3-1028
```

- The run is `1213-053253-0f251d`. Later launches continued it with `--resume-run 1213-053253-0f251d`, and the submitted model is its save `checkpoint-55`. Its launch logs show two trainer ranks at the start and four in the later launches; `CARDS, SERVERS = 4, 4` in `grpo_run.py` is the later layout.
- `grpo/watch_grpo.sh` is a second watcher that copies each save to the local machine.

Eval of a saved adapter on tier 1 (25 briefs, one episode each, temperature 0.7, top-p 0.95, 32,768 tokens per turn, the chat template's default reasoning effort):

```bash
cd competition/openrocket/training/sft_eval
# an SFT save
HALO_DIR=<repository root> HALO_MODAL_GPU=B200 uvx modal run --detach sft_eval.py --run sft-q073-800 --step 100 --workers 25
# a GRPO save
HALO_DIR=<repository root> HALO_MODAL_GPU=B200 uvx modal run --detach sft_eval.py --run grpo-0f251d --step <N> --workers 25 \
    --checkpoint-dir /mnt/halo/runs/1213-053253-0f251d/output/checkpoint-<N>
```

The matched pairs behind the manifest's result add `--pair --split --seed N --max-tokens 65536 --request-timeout 2400 --episode-timeout 4200` to the second command: `--pair` scores the base model in the same job with the same sampling seed, and `--split` gives it a server of its own. `sft_eval/mmlu_eval.py` runs the MMLU check on the base model and the adapter from one server.

`sft_eval/eval_when_saved.sh` waits for a save and runs the second command. `sft_eval/eval_final_max.sh` runs it with `--effort 0.99 --max-tokens 131072 --request-timeout 3600`. `grpo_run.py::score --run <run-id> --step <N>` scores a save and the base model on one server under the GRPO recipe's limits.

## Scoring a model

`sft_eval.py` is the one command that scores an adapter. It exports the adapter for the engine (`scripts/after_training/export_engine_adapter.py`), starts one vLLM server on a B200 from Halo's Inkling 2 image, loads the adapter beside the base model, checks that the adapter changes the server's log-probs, runs one episode per tier 1 brief with flights graded in its own container, and writes `summary.json` with mean Quality, mean reward, the solved count and one row per episode.

Without Modal, the command it runs inside the trainer image is:

```bash
python -m halo_integration.evaluate --env_type openrocket_competition \
    --dataset <tier 1 dataset> --split test --base_url http://<server>/v1 --model <served model name> \
    --num_examples 0 --num_samples 1 --max_workers 25 --max_tokens 32768 --request_timeout 900 \
    --episode_timeout 7200 --temperature 0.7 --top_p 0.95 --success_threshold 0.85 \
    --env_kwargs '{"tokenizer_name": "thinkingmachines/Inkling-2-Mini", "tokenizer_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", "grading_backend": "local", "episode_token_limit": 1048576, "carry_reasoning": true}' \
    --save_reasoning --output_path <out>.json --save_trajectories <out>.jsonl
```

It needs:

- **Halo and this folder on `PYTHONPATH`**, in a Halo image built with [halo-openrocket.Dockerfile](docker/halo-openrocket.Dockerfile) (`--build-arg BASE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).
- **Java and the OpenRocket 24.12 jar.** The jar is larger than 10 MB, so it is downloaded from the OpenRocket release page and checked against its SHA-256, not committed. The environment reads its path from `OPENROCKET_APP` and the JVM from `JAVA_HOME`.
- **The tier 1 dataset:** `python -m halo_integration.dataset_briefs --out <dir>` writes it from the briefs in `openrocket_env/data/briefs/tier1/`.
- **A vLLM server on Halo's Inkling 2 image on a B200**, started with the flags in `serve()` in `sft_eval.py`. vLLM serves LoRA over Mini's routed experts only on B200 and B300. The adapter is loaded through `/v1/load_lora_adapter`; the base model is scored by naming the base model in `--model`.

Halo's eval prints mean reward and the success rate. Mean Quality comes from the saved trajectories, as `_episode_summary` in `sft_eval.py` reads them. The bare command above is what the launcher runs through a wrapper; it was not run by hand outside Modal.

## What a clean checkout needs

- **Modal** with B200 access and a payment method, the volumes `halo-rocket` and `halo-rocket-adapters`, and the Modal secrets `halo-wandb` (`WANDB_API_KEY`) and `huggingface` (`HF_TOKEN`, for the model download). The launchers have no path that runs on a single local node.
- **The launchers' trainer image** starts from `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and puts the checkout first on `PYTHONPATH`, so the runs used this branch's Halo code, not the Halo inside the image.
- **The message-read patch,** which is not part of Halo: `training/sft/sft_files/deferred_messages.py` (the same file as `training/grpo/grpo_files/deferred_messages.py`) is installed at start-up by `sft_deferred.py` and `train_sft_start.py`. It moves Inkling-2-Mini's loop message read inside each looped layer's gradient checkpoint. Without it, rows near the 73,000-token limit the runs used do not fit on a B200.
- **The SFT dataset** is not rebuilt from this folder alone. The teacher rollouts need an API key for the inference provider and one for the sandbox grader, read from an untracked `.env`. The step from the builder's output to the 800 rows was not saved as a script; the rule and the chosen rows are in `sft-q073-800-selection.json`.
- **The tier 1 dataset on the volume** is read from `data/halo-competition-overfit`; `prepare_dataset` in `halo_integration/modal_loop/live_loop.py` writes it. Every dataset `build_grpo_dataset.py` writes has the same 25 briefs as its test split.
- **`evals/halo/setup.sh`** builds a virtual environment for running Halo's eval off the image against an API provider. `evals/halo/shims/` stands in for GPU-only packages Halo imports at load time.
- **The tests.** The [unit tests](tests/unit/) run with pytest from this folder and need the package's `dev` dependencies (`pyproject.toml`). The [integration tests](tests/integration/) need Java and the jar. The [Halo tests](tests/halo/) need Halo.

Not copied from the source repository: the benchmark results of other models, the leaderboard viewer's tests, a separate baseline harness (`wsp/`), the memory-profile jobs, an unreviewed test on H200s, the run diagnoses and the take-over notes.

## Third-party material

- **OpenRocket 24.12** is GPL-3.0 software. It is downloaded at image build time and not redistributed here.
- `openrocket_env/data/openrocket-parts-library.zip`, `openrocket_env/data/design/` (motors, materials, component presets) and `openrocket_env/mcp/data/` were exported from OpenRocket 24.12's bundled databases by `halo_integration/export_*.py`. The motor records carry the names and contact addresses of the people who contributed the thrust curves.
- The fonts under `openrocket_env/viewer/static/` are under the SIL Open Font License 1.1; each licence file sits beside its font.
- The tier 1 briefs restate the limits of real contests' public rule books in this project's own brief format; each brief names its rule book under `source`.
- The mission sentence of each generated brief was written by Claude Sonnet 5.5; the teacher rollouts are outputs of `thinkingmachines/Inkling-2-Small`.
