<a id="environments-racetrack"></a>

# Racetrack

A continuous control environment, where the agent has to follow the tracks while avoiding collisions with other vehicles.

Credits and many thanks to [@supperted825](https://github.com/supperted825) for the [idea and initial implementation](https://github.com/Farama-Foundation/HighwayEnv/issues/231).

![image](_static/animations/environments/racetrack-env.gif)

## Usage

```python
env = gym.make("racetrack-v0")
```

## Versions

| ID                   | Description                                                                          |
|----------------------|--------------------------------------------------------------------------------------|
| `racetrack-v0`       | Initial version. Same-segment neighbour search only. Preserved for reproducibility.  |
| `racetrack-v1`       | Connected-lane neighbour search enabled by default. Recommended for new experiments. |
| `racetrack-large-v0` | Large three-lane map. Same-segment neighbour search only.                            |
| `racetrack-large-v1` | Large map with connected-lane neighbour search enabled.                              |
| `racetrack-oval-v0`  | Oval map. Same-segment neighbour search only.                                        |
| `racetrack-oval-v1`  | Oval map with connected-lane neighbour search enabled.                               |

See [Neighbour vehicles](../dynamics/road/neighbour_vehicles.md#road-neighbour-vehicles) for details.

## Default configuration

```python
{
    "observation": {
        "type": "OccupancyGrid",
        "features": ['presence', 'on_road'],
        "grid_size": [[-18, 18], [-18, 18]],
        "grid_step": [3, 3],
        "as_image": False,
        "align_to_vehicle_axes": True
    },
    "action": {
        "type": "ContinuousAction",
        "longitudinal": False,
        "lateral": True,
        "target_speeds": [0, 5, 10],
    },
    "simulation_frequency": 15,
    "policy_frequency": 5,
    "duration": 300,
    "collision_reward": -1,
    "lane_centering_cost": 4,
    "lane_centering_reward": 1,
    "action_reward": -0.3,
    "controlled_vehicles": 1,
    "other_vehicles": 1,
    "speed_limit": 10.0,
    "terminate_off_road": True,
    "screen_width": 600,
    "screen_height": 600,
    "centering_position": [0.5, 0.5],
    "show_trajectories": False,
    "render_agent": True,
    "offscreen_rendering": None
}
```

More specifically, it is defined in:

#### *classmethod* RacetrackEnv.default_config() → dict

Default environment configuration.

Can be overloaded in environment implementations, or by calling configure().
:return: a configuration dict

## API

### *class* highway_env.envs.racetrack_env.RacetrackEnv(config: dict | None = None, render_mode: str | None = None)

A continuous control environment.

The agent needs to learn two skills:
- follow the tracks
- avoid collisions with other vehicles

Credits and many thanks to @supperted825 for the idea and
initial implementation.
See [https://github.com/Farama-Foundation/HighwayEnv/issues/231](https://github.com/Farama-Foundation/HighwayEnv/issues/231)

#### *classmethod* default_config() → dict

Default environment configuration.

Can be overloaded in environment implementations, or by calling configure().
:return: a configuration dict
