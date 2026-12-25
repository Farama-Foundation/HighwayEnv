import gymnasium as gym
import numpy as np
import pytest

import highway_env


gym.register_envs(highway_env)


@pytest.mark.parametrize(
    "action_config",
    [
        {"type": "ContinuousAction"},
        {"type": "DiscreteAction"},
        {"type": "DiscreteMetaAction"},
    ],
)
def test_action_type(action_config):
    env = gym.make("highway-v0", config={"action": action_config})
    env.reset()
    for _ in range(3):
        action = env.action_space.sample()
        obs, _, _, _, _ = env.step(action)
        assert env.action_space.contains(action)
        assert env.observation_space.contains(obs)
    env.close()


@pytest.mark.parametrize("env_id", ["two-way-v0", "merge-v1", "roundabout-v1"])
@pytest.mark.parametrize("action_type", ["ContinuousAction", "DiscreteAction"])
@pytest.mark.parametrize("observation_type", ["TimeToCollision", "Kinematics"])
def test_low_level_action_types(env_id, action_type, observation_type):
    """Environments accept vehicles without target speeds, target lane or route."""
    config = {
        "action": {"type": action_type},
        "observation": {"type": observation_type},
    }
    env = gym.make(env_id, config=config)
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(10):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated or truncated:
            env.reset()
    env.close()


@pytest.mark.parametrize("lateral", [False, True])
@pytest.mark.parametrize(
    "speed_range, acceleration",
    [(None, 1.0), ((0, 20), 1.0), ((30, 40), -1.0)],
)
def test_discrete_action_speed_range(lateral, speed_range, acceleration):
    config = {
        "vehicles_count": 0,
        "action": {
            "lateral": lateral,
            "speed_range": speed_range,
        },
    }
    continuous_env = gym.make(
        "highway-v0",
        config={**config, "action": {**config["action"], "type": "ContinuousAction"}},
    )
    discrete_env = gym.make(
        "highway-v0",
        config={**config, "action": {**config["action"], "type": "DiscreteAction"}},
    )
    continuous_action = np.array([acceleration, 0.0] if lateral else [acceleration])
    discrete_action = (
        (7 if lateral else 2) if acceleration > 0 else (1 if lateral else 0)
    )
    try:
        continuous_env.reset(seed=0)
        discrete_env.reset(seed=0)
        for _ in range(3):
            expected_obs, expected_reward, _, _, expected_info = continuous_env.step(
                continuous_action
            )
            obs, reward, _, _, info = discrete_env.step(discrete_action)
            assert info["speed"] == pytest.approx(expected_info["speed"])
            assert reward == pytest.approx(expected_reward)
            np.testing.assert_allclose(obs, expected_obs)
    finally:
        continuous_env.close()
        discrete_env.close()


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "env_name, action_config",
    [
        (
            "racetrack-v0",
            {"type": "ContinuousAction", "lateral": True, "longitudinal": False},
        ),
        ("highway-v0", {"type": "ContinuousAction"}),
    ],
)
def test_continuous_action_rejects_non_finite_values(
    env_name, action_config, invalid_value
):
    """Non-finite actions raise a clear error instead of corrupting the vehicle state (#564)."""
    env = gym.make(env_name, config={"action": action_config})
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape)
    action[0] = invalid_value
    with pytest.raises(ValueError, match="finite"):
        env.step(action)
    # The vehicle state is left untouched
    assert np.all(np.isfinite(env.unwrapped.vehicle.position))
    assert np.all(np.isfinite(env.unwrapped.vehicle.polygon()))
    env.close()
