"""Run Halo's environmental GRPO trainer with the classroom and competition environments."""

from halo.entrypoints.script import with_distributed_teardown  # ty: ignore[import-not-found]
from scripts.training.grpo.environmental import main  # ty: ignore[import-not-found]

from halo_integration.competition_env import register_competition
from halo_integration.environment import register_classroom

if __name__ == "__main__":
    register_classroom()
    register_competition()
    with_distributed_teardown(main)()
