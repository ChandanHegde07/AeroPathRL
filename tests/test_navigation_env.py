from dataclasses import replace

import numpy as np
import pytest

from config.env_config import ENV_CONFIG
from environment.local_env import DroneNavigationEnv


@pytest.fixture
def deterministic_env():
    cfg = replace(
        ENV_CONFIG,
        dynamic_obstacles=False,
        difficulty_level="easy",
        step_duration_sec=0.0,
        action_duration_sec=0.1,
    )
    env = DroneNavigationEnv(cfg)
    yield env
    env.close()


@pytest.mark.smoke
def test_reset_and_step_follow_gymnasium_contract(deterministic_env):
    observation, info = deterministic_env.reset(seed=123)
    next_obs, reward, terminated, truncated, step_info = deterministic_env.step(
        np.zeros(3, dtype=np.float32)
    )

    assert deterministic_env.observation_space.contains(observation)
    assert deterministic_env.observation_space.contains(next_obs)
    assert info["episode_step"] == 0
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert step_info["episode_step"] == 1


def test_reset_is_reproducible_for_a_seed(deterministic_env):
    first, _ = deterministic_env.reset(seed=7)
    second, _ = deterministic_env.reset(seed=7)

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("action", [np.zeros(2), np.array([0.0, 0.0, np.nan])])
def test_invalid_actions_are_rejected(deterministic_env, action):
    deterministic_env.reset(seed=1)

    with pytest.raises(ValueError):
        deterministic_env.step(action)


def test_action_is_clipped_to_safe_control_range(deterministic_env):
    deterministic_env.reset(seed=1)
    _, _, _, _, info = deterministic_env.step(np.array([9.0, 0.0, 0.0]))

    # A raw value of 9.0 must not move faster than the configured maximum.
    # Wind may reduce this slightly, so assert the safety bound rather than an
    # exact position.
    assert 0.0 <= info["position"][0] <= 0.5
