from dataclasses import replace

import numpy as np

from config.env_config import ENV_CONFIG
from environment.state_processing import StateProcessor


def test_mock_observation_matches_declared_dimension_and_bounds():
    processor = StateProcessor(replace(ENV_CONFIG))
    observation = processor.process_mock(
        position=(0.0, 0.0, -5.0),
        velocity=(999.0, -999.0, 0.0),
        sensor_readings=[-1.0, 999.0],
    )

    assert observation.shape == (processor.obs_dim,)
    assert observation.dtype == np.float32
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def test_missing_sensor_values_are_padded_to_max_range():
    cfg = replace(ENV_CONFIG, num_distance_sensors=4)
    processor = StateProcessor(cfg)

    observation = processor.process_mock(sensor_readings=[2.0])

    sensor_slice = observation[9:13]
    np.testing.assert_allclose(sensor_slice, [0.1, 1.0, 1.0, 1.0])
