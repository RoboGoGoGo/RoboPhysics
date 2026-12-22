"""Robot dynamics, thin sheets and fluid simulation in SI units."""

from .world import World as World


def make(task, *, seed=0, terminate_on_success=False):
    """Build a ready-to-step environment from an example name, task dict or TaskConfig."""
    from .env import TaskEnv
    from .task_config import TaskConfig
    from .tasks import example

    if isinstance(task, str):
        task = example(task)
    if not isinstance(task, TaskConfig):
        task = TaskConfig.from_dict(task)
    return TaskEnv(task, seed=seed, terminate_on_success=terminate_on_success)
