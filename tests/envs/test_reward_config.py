import gymnasium as gym
import pytest

import highway_env


gym.register_envs(highway_env)


def make(env_id, **config):
    env = gym.make(env_id, config=config).unwrapped
    env.reset(seed=0)
    return env


@pytest.mark.parametrize(
    "lateral, expected", [(True, [1, 0, 1, 0, 0]), (False, [0] * 3)]
)
def test_highway_lane_change_reward(lateral, expected):
    env = make("highway-v0", action={"type": "DiscreteMetaAction", "lateral": lateral})
    actions = range(env.action_space.n)
    assert [env._rewards(a)["lane_change_reward"] for a in actions] == expected


def test_highway_continuous_action():
    env = make("highway-v0", action={"type": "ContinuousAction"})
    assert env._rewards(env.action_space.sample())["lane_change_reward"] == 0


def test_two_way_collision_reward():
    env = make("two-way-v0", collision_reward=-10)
    env.vehicle.crashed = True
    assert env._reward(1) < -5


def test_u_turn_offroad_terminal():
    env = make("u-turn-v0", offroad_terminal=True)
    env.vehicle.position += [0, 1000]
    assert env._is_terminated()
