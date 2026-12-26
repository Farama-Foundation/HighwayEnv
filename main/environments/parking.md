<a id="environments-parking"></a>

# Parking

A goal-conditioned continuous control task in which the ego-vehicle must park in a given space with the appropriate heading.

![image](_static/animations/environments/parking-env.gif)

## Usage

```python
env = gym.make("parking-v0")
```

## Versions

| ID                        | Description                                               |
|---------------------------|-----------------------------------------------------------|
| `parking-v0`              | Default parking task with an empty lot.                   |
| `parking-ActionRepeat-v0` | Lower policy frequency (1 Hz) and shorter episode (20 s). |
| `parking-parked-v0`       | Lot populated with 10 parked vehicles as obstacles.       |

## Observation space

The default `KinematicsGoal` observation is goal-conditioned, for use with goal-based algorithms such as Hindsight Experience Replay (HER).
The observation space is therefore a Gymnasium `Dict` space rather than a `Box` space, with `observation`, `achieved_goal` and `desired_goal` keys (see [KinematicsGoal](../observations/index.md#observations)).
As a result, `env.observation_space.shape` is `None`, and the shape of each component must be read from its key:

```python
env = gym.make("parking-v0")
print(env.observation_space["observation"].shape)  # (6,)
print(env.observation_space["achieved_goal"].shape)  # (6,)
print(env.observation_space["desired_goal"].shape)  # (6,)
```

For an agent that expects a flat array, the three components can be concatenated into a single `Box` space with Gymnasium’s `FlattenObservation` wrapper:

```python
from gymnasium.wrappers import FlattenObservation

env = FlattenObservation(gym.make("parking-v0"))
print(env.observation_space.shape)  # (18,)
```

## Default configuration

```python
{
    "observation": {
        "type": "KinematicsGoal",
        "features": ['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h'],
        "scales": [100, 100, 5, 5, 1, 1],
        "normalize": False
    },
    "action": {
        "type": "ContinuousAction"
    },
    "reward_weights": [1, 0.3, 0, 0, 0.02, 0.02],
    "success_goal_reward": 0.12,
    "collision_reward": -5,
    "steering_range": np.deg2rad(45),
    "simulation_frequency": 15,
    "policy_frequency": 5,
    "duration": 100,
    "controlled_vehicles": 1,
    "vehicles_count": 0,
    "add_walls": True,
    "screen_width": 600,
    "screen_height": 300,
    "centering_position": [0.5, 0.5],
    "scaling": 7,
    "show_trajectories": False,
    "render_agent": True,
    "offscreen_rendering": None
}
```

More specifically, it is defined in:

#### *classmethod* ParkingEnv.default_config() → dict

Default environment configuration.

Can be overloaded in environment implementations, or by calling configure().
:return: a configuration dict

## API

### *class* highway_env.envs.parking_env.ParkingEnv(config: dict = None, render_mode: str | None = None)

A continuous control environment.

It implements a reach-type task, where the agent observes their position and speed and must
control their acceleration and steering so as to reach a given goal.

Credits to Munir Jojo-Verge for the idea and initial implementation.

#### *classmethod* default_config() → dict

Default environment configuration.

Can be overloaded in environment implementations, or by calling configure().
:return: a configuration dict

#### define_spaces() → None

Set the types and spaces of observation and action from config.

#### compute_reward(achieved_goal: ndarray, desired_goal: ndarray, info: dict, p: float = 0.5) → float

Proximity to the goal is rewarded

We use a weighted p-norm

* **Parameters:**
  * **achieved_goal** – the goal that was achieved
  * **desired_goal** – the goal that was desired
  * **info** (*dict*) – any supplementary information
  * **p** – the Lp^p norm used in the reward. Use p<1 to have high kurtosis for rewards in [0, 1]
* **Returns:**
  the corresponding reward
