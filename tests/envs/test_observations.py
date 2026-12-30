import gymnasium as gym
import numpy as np
import pytest

import highway_env
from highway_env.vehicle.objects import Obstacle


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


def test_kinematics_obstacle_features():
    # Regression: obstacles had no heading and lane offsets, so that these
    # features were NaN as soon as an obstacle was observed.
    features = ["presence", "x", "heading", "long_off", "lat_off", "ang_off"]
    config = {
        "observation": {
            "type": "Kinematics",
            "features": features,
            "absolute": True,
            "normalize": False,
        }
    }
    env = gym.make("highway-v0", config=config)
    env.reset(seed=0)
    ego, road = env.unwrapped.vehicle, env.unwrapped.road
    long, _ = ego.lane.local_coordinates(ego.position)
    obstacle = Obstacle(road, ego.lane.position(long + 10, 0.5), heading=0.1)
    road.vehicles = [ego]
    road.objects = [obstacle]
    obs = env.unwrapped.observation_type.observe()
    np.testing.assert_allclose(
        obs[1], [1, obstacle.position[0], 0.1, long + 10, 0.5, 0.1], rtol=1e-5
    )
    env.close()


if __name__ == "__main__":
    pytest.main([__file__])
