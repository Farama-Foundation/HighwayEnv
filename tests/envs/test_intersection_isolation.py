import gymnasium as gym

import highway_env
from highway_env.vehicle.behavior import IDMVehicle


gym.register_envs(highway_env)


def _highway_positions():
    env = gym.make("highway-v0")
    env.reset(seed=0)
    for _ in range(5):
        env.step(1)
    positions = [
        round(float(vehicle.position[0]), 2)
        for vehicle in env.unwrapped.road.vehicles[:4]
    ]
    env.close()
    return positions


def test_intersection_reset_does_not_change_other_traffic():
    defaults = (
        IDMVehicle.DISTANCE_WANTED,
        IDMVehicle.COMFORT_ACC_MAX,
        IDMVehicle.COMFORT_ACC_MIN,
    )
    before = _highway_positions()

    env = gym.make("intersection-v1")
    env.reset(seed=0)
    others = [
        vehicle
        for vehicle in env.unwrapped.road.vehicles
        if vehicle not in env.unwrapped.controlled_vehicles
    ]
    assert others
    for vehicle in others:
        assert vehicle.DISTANCE_WANTED == 7
        assert vehicle.COMFORT_ACC_MAX == 6
        assert vehicle.COMFORT_ACC_MIN == -3
    env.close()

    assert (
        IDMVehicle.DISTANCE_WANTED,
        IDMVehicle.COMFORT_ACC_MAX,
        IDMVehicle.COMFORT_ACC_MIN,
    ) == defaults
    assert _highway_positions() == before
