import gymnasium as gym
import numpy as np
import pytest

import highway_env


gym.register_envs(highway_env)

IDLE, FASTER, SLOWER = 1, 3, 4


def drive(env_id, actions, seed=0, alone=False):
    """Drive until the episode ends, optionally without other vehicles."""
    env = gym.make(env_id)
    observations, rewards = [env.reset(seed=seed)[0]], []
    vehicle = env.unwrapped.vehicle
    if alone:
        env.unwrapped.road.vehicles = [vehicle]
    for action in actions:
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(obs)
        rewards.append(reward)
        if terminated or truncated:
            break
    env.close()
    return np.array(observations), np.array(rewards), vehicle.crashed


def test_only_the_reward_differs_from_v1():
    crashes = 0
    for seed, actions in enumerate(np.random.default_rng(0).integers(5, size=(10, 11))):
        obs_v1, rewards_v1, crashed_v1 = drive("roundabout-v1", actions, seed)
        obs_v2, rewards_v2, crashed_v2 = drive("roundabout-v2", actions, seed)
        np.testing.assert_array_equal(obs_v1, obs_v2)
        assert crashed_v1 == crashed_v2
        assert not np.allclose(rewards_v1, rewards_v2)
        crashes += crashed_v2
    assert crashes > 0


def test_waiting_is_worth_nothing():
    waiting = drive("roundabout-v2", [SLOWER] * 11, alone=True)[1]
    driving = drive("roundabout-v2", [FASTER] * 11, alone=True)[1]
    np.testing.assert_allclose(waiting, 0)
    np.testing.assert_allclose(driving, 1)


def test_a_crash_costs_one():
    for seed in range(20):
        _, rewards, crashed = drive("roundabout-v2", [IDLE] * 11, seed)
        if crashed:
            assert rewards[-1] == pytest.approx(rewards[0] - 1)
            return
    pytest.fail("No seed led to a crash.")
