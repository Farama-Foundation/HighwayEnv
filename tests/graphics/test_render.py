import gymnasium as gym
import numpy as np
import pytest

import highway_env


gym.register_envs(highway_env)


@pytest.mark.parametrize("env_spec", ["highway-v0", "merge-v0"])
def test_render(env_spec):
    env = gym.make(env_spec, render_mode="rgb_array").unwrapped
    env.reset()
    img = env.render()
    env.close()
    assert isinstance(img, np.ndarray)
    assert img.shape == (
        env.config["screen_height"],
        env.config["screen_width"],
        3,
    )  # (H,W,C)


@pytest.mark.parametrize("env_spec", ["highway-v0", "merge-v0"])
def test_obs_grayscale(env_spec, stack_size=4):
    env = gym.make(env_spec).unwrapped
    env.config.update(
        {
            "offscreen_rendering": True,
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": (
                    env.config["screen_width"],
                    env.config["screen_height"],
                ),
                "stack_size": stack_size,
                "weights": [0.2989, 0.5870, 0.1140],
            },
        }
    )
    obs, info = env.reset()
    env.close()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (
        stack_size,
        env.config["screen_width"],
        env.config["screen_height"],
    )


@pytest.mark.parametrize("cells", [3, 16, 60, 61, 62, 123])
def test_render_lidar_observation(cells):
    """Rendering a lidar observation draws one sector per cell.

    Before v1.12.2, the angles were calculated by accumulating a float step,
    which for some cell counts would produced one angle too many and the drawing
    logic then result in an IndexError.
    """
    env = gym.make(
        "highway-v0",
        render_mode="rgb_array",
        config={"observation": {"type": "LidarObservation", "cells": cells}},
    ).unwrapped
    env.reset(seed=0)
    img = env.render()
    env.close()

    assert isinstance(img, np.ndarray)
    assert img.shape == (
        env.config["screen_height"],
        env.config["screen_width"],
        3,
    )


def test_render_fixed_view_center():
    """The "view_center" configuration keeps the view on a fixed world position."""
    view_center = [100.0, 4.0]
    env = gym.make(
        "highway-v0",
        render_mode="rgb_array",
        config={"view_center": view_center, "centering_position": [0.5, 0.5]},
    ).unwrapped
    env.reset(seed=0)
    first_frame = env.render()
    assert np.allclose(env.viewer.window_position(), view_center)
    surface = env.viewer.sim_surface
    assert np.allclose(
        surface.origin,
        np.array(view_center)
        - np.array([surface.get_width(), surface.get_height()]) / 2 / surface.scaling,
    )

    # The view does not follow the ego-vehicle as it drives along the road
    for _ in range(3):
        env.step(env.action_type.actions_indexes["IDLE"])
    env.render()
    assert np.allclose(env.viewer.window_position(), view_center)
    assert not np.allclose(env.vehicle.position, view_center)
    env.close()
    assert first_frame.shape == (
        env.config["screen_height"],
        env.config["screen_width"],
        3,
    )


def test_render_default_view_follows_ego_vehicle():
    env = gym.make("highway-v0", render_mode="rgb_array").unwrapped
    env.reset(seed=0)
    env.render()
    assert env.config["view_center"] is None
    assert np.allclose(env.viewer.window_position(), env.vehicle.position)
    env.close()


def test_view_center_does_not_apply_to_grayscale_observation():
    """The image observation keeps following the observer vehicle when "view_center" is set."""
    env = gym.make(
        "highway-v0",
        config={
            "view_center": [0.0, 6.0],
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": (128, 64),
                "stack_size": 1,
                "weights": [0.2989, 0.5870, 0.1140],
            },
        },
    ).unwrapped
    env.reset(seed=0)
    for _ in range(3):
        env.step(env.action_type.actions_indexes["IDLE"])
    viewer = env.observation_type.viewer
    assert np.allclose(viewer.window_position(), env.vehicle.position)
    assert not np.allclose(viewer.window_position(), [0.0, 6.0])
    env.close()
