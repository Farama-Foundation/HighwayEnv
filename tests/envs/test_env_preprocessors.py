import gymnasium as gym

import highway_env


gym.register_envs(highway_env)


def test_preprocessors():
    env = gym.make("highway-v0").unwrapped
    env = env.simplify()
    env = env.change_vehicles("highway_env.vehicle.behavior.IDMVehicle")
    env = env.set_preferred_lane(0)
    env = env.set_route_at_intersection("random")
    env = env.set_vehicle_field(("crashed", False))
    env = env.call_vehicle_method(("plan_route_to", "1"))
    env = env.randomize_behavior()

    env.reset()
    for _ in range(3):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
    env.close()

    assert env.observation_space.contains(obs)
    assert 0 <= reward <= 1


def test_set_preferred_lane_zero():
    env = gym.make("highway-v0").unwrapped
    env.reset(seed=0)
    env.road.vehicles[1].route = [("0", "1", 2)]

    env_copy = env.set_preferred_lane(0)

    assert env_copy.road.vehicles[1].route == [("0", "1", 0)]
    env.close()


def test_set_vehicle_field_skips_ego_vehicle():
    env = gym.make("highway-v0").unwrapped
    env.reset(seed=0)

    env_copy = env.set_vehicle_field(("color", (1, 2, 3)))

    assert getattr(env_copy.vehicle, "color", None) != (1, 2, 3)
    assert all(v.color == (1, 2, 3) for v in env_copy.road.vehicles[1:])
    env.close()
