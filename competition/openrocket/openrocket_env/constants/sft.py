"""Set the defaults for turning saved teacher rollouts into an SFT dataset (halo_integration/build_sft_dataset.py)."""

# The student's tokenizer and chat template. Inkling-2-Small rollouts render with it unchanged.
SFT_TOKENIZER = "thinkingmachines/Inkling-2-Mini"
SFT_TOKENIZER_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

# Keep a rollout whose Quality is strictly above this. Quality is 0 for any illegal or unsafe design, so the
# threshold also keeps only designs that passed every check.
SFT_MIN_QUALITY = 0.5

# Keep a rollout whose whole rendered conversation (tools, brief, every turn's reasoning) is at most this many
# tokens. Inkling-2-Mini SFT hit a CUDA fault at 81,920 tokens and NaN losses from about 87k, so this sits under both.
SFT_MAX_TOKENS = 73_000

# Validation holds out whole briefs, this many per brief family, so no brief has rollouts on both sides.
SFT_VAL_BRIEFS_PER_FAMILY = 25
SFT_SPLIT_SEED = 0
