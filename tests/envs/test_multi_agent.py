import gymnasium as gym
import numpy as np
import pytest

import highway_env


gym.register_envs(highway_env)

ENV_IDS = [
    "merge-v0",
    "merge-v1",
    "merge-generic-v1",
    "roundabout-v0",
    "roundabout-v1",
    "roundabout-generic-v1",
]


def make_multi_agent_env(env_id, controlled_vehicles):
    return gym.make(
        env_id,
        config={
            "controlled_vehicles": controlled_vehicles,
            "action": {
                "type": "MultiAgentAction",
                "action_config": {"type": "DiscreteMetaAction"},
            },
            "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {"type": "Kinematics"},
            },
        },
    )


@pytest.mark.parametrize("env_id", ENV_IDS)
@pytest.mark.parametrize("controlled_vehicles", [1, 2, 5])
def test_controlled_vehicles(env_id, controlled_vehicles):
    env = make_multi_agent_env(env_id, controlled_vehicles)
    obs, info = env.reset(seed=0)
    assert len(env.unwrapped.controlled_vehicles) == controlled_vehicles
    assert len(obs) == controlled_vehicles
    assert env.observation_space.contains(obs)

    obs, reward, _, _, info = env.step((1,) * controlled_vehicles)
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert len(info["agents_rewards"]) == controlled_vehicles
    assert len(info["agents_terminated"]) == controlled_vehicles
    env.close()


@pytest.mark.parametrize("env_id", ENV_IDS)
@pytest.mark.parametrize("seed", range(5))
def test_vehicles_do_not_overlap_at_reset(env_id, seed):
    env = make_multi_agent_env(env_id, controlled_vehicles=8)
    env.reset(seed=seed)
    controlled_vehicles = env.unwrapped.controlled_vehicles
    for vehicle in controlled_vehicles:
        for other in env.unwrapped.road.vehicles:
            if other is not vehicle and other.lane_index == vehicle.lane_index:
                distance = np.linalg.norm(other.position - vehicle.position)
                assert distance > vehicle.LENGTH
    env.close()


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_lane_change_reward_is_per_agent(env_id):
    env = make_multi_agent_env(env_id, controlled_vehicles=2).unwrapped
    env.reset(seed=0)
    first, second = env._agents_rewards((1, 0))
    assert not first["lane_change_reward"]
    assert second["lane_change_reward"]
    assert env._rewards((1, 0))["lane_change_reward"] == 0.5
    env.close()


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_collision_of_any_agent_terminates(env_id):
    env = make_multi_agent_env(env_id, controlled_vehicles=2).unwrapped
    env.reset(seed=0)
    assert not env._is_terminated()
    env.controlled_vehicles[1].crashed = True
    assert env._is_terminated()
    assert env._info(None, (1, 1))["agents_terminated"] == (False, True)
    env.close()


@pytest.mark.parametrize("env_id", ["merge-v1", "merge-generic-v1"])
def test_merge_ends_when_all_agents_passed(env_id):
    env = make_multi_agent_env(env_id, controlled_vehicles=2).unwrapped
    env.reset(seed=0)
    first, second = env.controlled_vehicles
    first.position[0] = 400
    assert not env._is_terminated()
    second.position[0] = 400
    assert env._is_terminated()
    env.close()
