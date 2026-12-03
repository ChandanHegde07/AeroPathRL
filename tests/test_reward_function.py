from dataclasses import replace

import pytest

from config.env_config import ENV_CONFIG
from environment.reward_function import RewardFunction


@pytest.fixture
def reward_function():
    return RewardFunction(replace(ENV_CONFIG))


def test_goal_reward_takes_priority_over_other_reward_components(reward_function):
    reward, info = reward_function.compute(
        position=(30.0, 0.0, -10.0),
        prev_position=(0.0, 0.0, -5.0),
        has_collided=False,
        out_of_bounds=True,
        goal_reached=True,
    )

    assert reward == reward_function.cfg.reward_goal_reached
    assert info.goal == reward
    assert info.collision == info.boundary == info.progress == 0.0


def test_collision_reward_takes_priority_over_boundary_and_progress(reward_function):
    reward, info = reward_function.compute(
        position=(100.0, 0.0, -10.0),
        prev_position=(0.0, 0.0, -5.0),
        has_collided=True,
        out_of_bounds=True,
        goal_reached=False,
    )

    assert reward == reward_function.cfg.reward_collision
    assert info.collision == reward
    assert info.boundary == info.progress == 0.0


def test_moving_toward_goal_improves_reward(reward_function):
    toward, _ = reward_function.compute(
        position=(10.0, 0.0, -5.0),
        prev_position=(0.0, 0.0, -5.0),
        has_collided=False,
        out_of_bounds=False,
        goal_reached=False,
    )
    away, _ = reward_function.compute(
        position=(-10.0, 0.0, -5.0),
        prev_position=(0.0, 0.0, -5.0),
        has_collided=False,
        out_of_bounds=False,
        goal_reached=False,
    )

    assert toward > away
