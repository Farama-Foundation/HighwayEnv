import gymnasium as gym
import pytest

import highway_env


gym.register_envs(highway_env)


@pytest.mark.parametrize("env_id", ["racetrack-oval-v0", "racetrack-oval-v1"])
@pytest.mark.parametrize("config", [{"length": 0}, {"length": 0, "no_lanes": 0}])
def test_racetrack_oval_random_track_follows_seed(env_id, config):
    def make_track(seed):
        env = gym.make(env_id, config=config)
        env.reset(seed=seed)
        lanes = env.unwrapped.road.network.graph["a"]["b"]
        ego_lane = env.unwrapped.vehicle.lane_index
        env.close()
        return lanes[0].length, len(lanes), ego_lane

    length, no_lanes, ego_lane = make_track(seed=0)
    assert make_track(seed=0) == (length, no_lanes, ego_lane)
    assert ego_lane[:2] == ("a", "b")
    assert ego_lane[2] < no_lanes
