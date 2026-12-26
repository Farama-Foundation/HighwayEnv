import gymnasium as gym
import pytest

import highway_env


gym.register_envs(highway_env)


@pytest.mark.parametrize("lanes_count", [1, 2, 3, 4])
def test_merge_generic_rewards_follow_lanes_count(lanes_count):
    env = gym.make("merge-generic-v1", config={"lanes_count": lanes_count}).unwrapped
    env.reset(seed=0)

    # Keep every other vehicle out of the merging lane
    for vehicle in env.road.vehicles:
        vehicle.lane_index = ("a", "b", 0)
    slow_vehicle = env.road.vehicles[1]
    slow_vehicle.lane_index = ("b", "c", lanes_count)
    slow_vehicle.speed, slow_vehicle.target_speed = 10, 30
    env.vehicle.lane_index = ("a", "b", lanes_count - 1)

    rewards = env._rewards(1)

    assert rewards["merging_speed_reward"] == pytest.approx(2 / 3)
    assert rewards["right_lane_reward"] == (1 if lanes_count > 1 else 0)
    env.close()
