<a id="environments-merge"></a>

# Merge

In this task, the ego-vehicle starts on a main highway but soon approaches a road junction with incoming vehicles on the access ramp. The agent’s objective is now to maintain a high speed while making room for the vehicles so that they can safely merge in the traffic.

![image](_static/animations/environments/merge-env.gif)

## Usage

```python
env = gym.make("merge-v0")
```

## Versions

| ID                 | Description                                                                                                                      |
|--------------------|----------------------------------------------------------------------------------------------------------------------------------|
| `merge-v0`         | Initial version. Same-segment neighbour search only (`neighbour_vehicles_connected_lanes=False`). Preserved for reproducibility. |
| `merge-v1`         | Connected-lane neighbour search enabled by default. Recommended for new experiments.                                             |
| `merge-generic-v0` | Generic configurable merge map. Same-segment neighbour search only.                                                              |
| `merge-generic-v1` | Generic merge map with connected-lane neighbour search enabled.                                                                  |

See [Neighbour vehicles](../dynamics/road/neighbour_vehicles.md#road-neighbour-vehicles) for details.

## Default configuration

```python
{
    "observation": {
        "type": "Kinematics"
    },
    "action": {
        "type": "DiscreteMetaAction"
    },
    "collision_reward": -1,
    "right_lane_reward": 0.1,
    "high_speed_reward": 0.2,
    "reward_speed_range": [20, 30],
    "merging_speed_reward": -0.5,
    "lane_change_reward": -0.05,
    "simulation_frequency": 15,  # [Hz]
    "policy_frequency": 1,  # [Hz]
    "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
    "screen_width": 600,  # [px]
    "screen_height": 150,  # [px]
    "centering_position": [0.3, 0.5],
    "scaling": 5.5,
    "show_trajectories": False,
    "render_agent": True,
    "offscreen_rendering": None
}
```

More specifically, it is defined in:

#### *classmethod* MergeEnv.default_config() → dict

Default environment configuration.

Can be overloaded in environment implementations, or by calling configure().
:return: a configuration dict

## API

### *class* highway_env.envs.merge_env.MergeEnv(config: dict | None = None, render_mode: str | None = None)

A highway merge negotiation environment.

The ego-vehicle is driving on a highway and approached a merge, with some vehicles incoming on the access ramp.
It is rewarded for maintaining a high speed and avoiding collisions, but also making room for merging
vehicles.

#### *classmethod* default_config() → dict

Default environment configuration.

Can be overloaded in environment implementations, or by calling configure().
:return: a configuration dict
