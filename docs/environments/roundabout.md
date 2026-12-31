(environments-roundabout)=

```{eval-rst}
.. currentmodule:: highway_env.envs.roundabout_env
```

# Roundabout

In this task, the ego-vehicle is approaching a roundabout with flowing traffic. It will follow its planned route automatically, but has to handle lane changes and longitudinal control to pass the roundabout as fast as possible while avoiding collisions.

```{figure} ../_static/animations/environments/roundabout-env.gif
:align: center
:name: fig:roundabout_env
:width: 80%
```

## Usage

```python
env = gym.make("roundabout-v2")
```

## Versions

| ID | Description |
|---|---|
| `roundabout-v0` | Initial version. Same-segment neighbour search only. Preserved for reproducibility. |
| `roundabout-v1` | Connected-lane neighbour search enabled by default. |
| `roundabout-v2` | `roundabout-v1` with a reward that does not pay for waiting. Recommended for new experiments. |
| `roundabout-generic-v0` | Initial generic roundabout map. Same-segment neighbour search only. |
| `roundabout-generic-v1` | Generic roundabout map with connected-lane neighbour search enabled. |

See {ref}`road-neighbour-vehicles` for details.

### Reward of `roundabout-v2`

In `roundabout-v1`, {ref}`normalizing the reward <rewards>` makes a step at standstill worth 0.83 and a step at full speed 1, so an agent can collect 83% of the highest return by waiting in front of the roundabout. `roundabout-v2` sets `high_speed_reward` to 1 and `normalize_reward` to `False`. A step at standstill is then worth 0 and a step at full speed 1, and a crash costs 1.

## Default configuration

```python
{
    "observation": {
        "type": "Kinematics",
        "absolute": True,
        "features_range": {
            "x": [-100, 100],
            "y": [-100, 100],
            "vx": [-15, 15],
            "vy": [-15, 15],
        },
    },
    "action": {
        "type": "DiscreteMetaAction",
        "target_speeds": [0, 8, 16],
    },
    "incoming_vehicle_destination": None,
    "collision_reward": -1,
    "high_speed_reward": 0.2,
    "right_lane_reward": 0,
    "lane_change_reward": -0.05,
    "normalize_reward": True,
    "duration": 11,  # [s]
    "simulation_frequency": 15,  # [Hz]
    "policy_frequency": 1,  # [Hz]
    "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
    "screen_width": 600,  # [px]
    "screen_height": 600,  # [px]
    "centering_position": [0.5, 0.6],
    "scaling": 5.5,
    "show_trajectories": False,
    "render_agent": True,
    "offscreen_rendering": None
}
```

More specifically, it is defined in:

```{eval-rst}
.. automethod:: RoundaboutEnv.default_config
    :no-index:
```

## API

```{eval-rst}
.. autoclass:: RoundaboutEnv
    :members:

.. autoclass:: RoundaboutEnvV2
```
