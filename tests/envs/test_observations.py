import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

import highway_env
from highway_env import utils


gym.register_envs(highway_env)


@pytest.mark.parametrize(
    "observation_config",
    [
        {"type": "LidarObservation"},
        {
            "type": "DictObservation",
            "observation_configs": {
                "lidar": {"type": "LidarObservation"},
                "kinematics": {"type": "Kinematics"},
            },
        },
    ],
)
def test_observation_type(observation_config):
    env = gym.make("parking-v0", config={"observation": observation_config})
    env.reset()
    for _ in range(3):
        action = env.action_space.sample()
        obs, _, _, _, _ = env.step(action)
        assert env.action_space.contains(action)
        assert env.observation_space.contains(obs)
        if observation_config["type"] == "DictObservation":
            assert isinstance(obs, dict)
            assert set(obs.keys()) == set(observation_config["observation_configs"])
    env.close()


def test_occupancy_grid_shape_no_uint8_overflow():
    # Regression: grid_shape was cast to uint8 and silently wrapped
    # (mod 256) for grids with more than 255 cells along an axis.
    config = {
        "observation": {
            "type": "OccupancyGrid",
            "grid_size": [[-300, 300], [-10, 10]],
            "grid_step": [2, 2],
        }
    }
    env = gym.make("highway-v0", config=config)
    obs, _ = env.reset()
    # 4 default features (presence, vx, vy, on_road) x 300 x 10 cells
    assert env.observation_space.shape == (4, 300, 10)
    assert obs.shape == (4, 300, 10)
    env.close()


def test_kinematics_vehicles_count_one():
    # Regression: vehicles_count=1 requests zero neighbours, but a count of
    # zero was treated as "no limit" and every nearby vehicle was returned.
    config = {"observation": {"type": "Kinematics", "vehicles_count": 1}}
    env = gym.make("highway-v0", config=config)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.shape == (1, 5)
    assert obs.shape == (1, 5)
    assert env.observation_space.contains(obs)
    env.close()


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize("clip", [True, False])
def test_kinematics_normalize_matches_per_feature_mapping(clip):
    env = gym.make(
        "highway-fast-v0", config={"observation": {"type": "Kinematics", "clip": clip}}
    )
    env.reset(seed=0)
    observation_type = env.unwrapped.observation_type
    observation_type.observe()  # sets the default features_range
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.normal(scale=300, size=(5, len(observation_type.features))),
        columns=observation_type.features,
    )

    expected = df.copy()
    for feature, (low, high) in observation_type.features_range.items():
        if feature in expected:
            expected[feature] = utils.lmap(expected[feature], [low, high], [-1, 1])
            if clip:
                expected[feature] = np.clip(expected[feature], -1, 1)

    actual = observation_type.normalize_obs(df.copy())
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    env.close()
