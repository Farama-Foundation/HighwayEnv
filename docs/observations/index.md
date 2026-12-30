(observations)=

% py:currentmodule::highway_env.envs.common.observation

# Observations

For all environments, **several types of observations** can be used. They are defined in the
{py:mod}`~highway_env.envs.common.observation` module.
Each environment comes with a *default* observation, which can be changed or customised using
{ref}`environment configurations <configuration>`. For instance,

```python
import gymnasium as gym
import highway_env

env = gym.make(
    'highway-v0',
    config={
        "observation": {
            "type": "OccupancyGrid",
            "vehicles_count": 15,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "features_range": {
                "x": [-100, 100],
                "y": [-100, 100],
                "vx": [-20, 20],
                "vy": [-20, 20]
            },
            "grid_size": [[-27.5, 27.5], [-27.5, 27.5]],
            "grid_step": [5, 5],
            "absolute": False
        }
    }
)
env.reset()
```

```{note}
The `"type"` field in the observation configuration takes values defined in
{py:func}`~highway_env.envs.common.observation.observation_factory` (see source)
```

## Kinematics

The {py:class}`~highway_env.envs.common.observation.KinematicObservation` is a $V\times F$ array that describes a
list of $V$ nearby vehicles by a set of features of size $F$, listed in the `"features"` configuration field.
For instance:

| Vehicle     | $x$   | $y$  | $v_x$ | $v_y$ |
| ----------- | ----- | ---- | ----- | ----- |
| ego-vehicle | 5.0   | 4.0  | 15.0  | 0     |
| vehicle 1   | -10.0 | 4.0  | 12.0  | 0     |
| vehicle 2   | 13.0  | 8.0  | 13.5  | 0     |
| ...         | ...   | ...  | ...   | ...   |
| vehicle V   | 22.2  | 10.5 | 18.0  | 0.5   |

```{note}
The ego-vehicle is always described in the first row. The default is 'presence', 'x', 'y', 'vx', 'vy', five features.
```

If configured with `normalize=True` (default), the observation is normalized within a fixed range, which gives for
the range \[100, 100, 20, 20\]:

| Vehicle     | $x$   | $y$   | $v_x$ | $v_y$ |
| ----------- | ----- | ----- | ----- | ----- |
| ego-vehicle | 0.05  | 0.04  | 0.75  | 0     |
| vehicle 1   | -0.1  | 0.04  | 0.6   | 0     |
| vehicle 2   | 0.13  | 0.08  | 0.675 | 0     |
| ...         | ...   | ...   | ...   | ...   |
| vehicle V   | 0.222 | 0.105 | 0.9   | 0.025 |

If configured with `absolute=False`, the coordinates are relative to the ego-vehicle, except for the ego-vehicle
which stays absolute.

| Vehicle     | $x$   | $y$   | $v_x$  | $v_y$ |
| ----------- | ----- | ----- | ------ | ----- |
| ego-vehicle | 0.05  | 0.04  | 0.75   | 0     |
| vehicle 1   | -0.15 | 0     | -0.15  | 0     |
| vehicle 2   | 0.08  | 0.04  | -0.075 | 0     |
| ...         | ...   | ...   | ...    | ...   |
| vehicle V   | 0.172 | 0.065 | 0.15   | 0.025 |

```{note}
The number $V$ of vehicles is constant and configured by the `vehicles_count` field, so that the
observation has a fixed size. If fewer vehicles than `vehicles_count` are observed, the last rows are placeholders
filled with zeros. The `presence` feature can be used to detect such cases, since it is set to 1 for any observed
vehicle and 0 for placeholders.
```

| Feature      | Description                                                         |
| ------------ | ------------------------------------------------------------------- |
| $presence$   | Disambiguate agents at 0 offset from non-existent agents.           |
| $x$          | World offset of ego vehicle or offset to ego vehicle on the x axis. |
| $y$          | World offset of ego vehicle or offset to ego vehicle on the y axis. |
| $vx$         | Velocity on the x axis of vehicle.                                  |
| $vy$         | Velocity on the y axis of vehicle.                                  |
| $heading$    | Heading of vehicle in radians.                                      |
| $cos_h$      | Trigonometric heading of vehicle.                                   |
| $sin_h$      | Trigonometric heading of vehicle.                                   |
| $cos_d$      | Trigonometric direction to the vehicle's destination.               |
| $sin_d$      | Trigonometric direction to the vehicle's destination.               |
| $long_{off}$ | Longitudinal offset to closest lane.                                |
| $lat_{off}$  | Lateral offset to closest lane.                                     |
| $ang_{off}$  | Angular offset to closest lane.                                     |

### Example configuration (kinematics)

```{eval-rst}
.. jupyter-execute::
    :stderr:

    import gymnasium as gym
    import highway_env

    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 15,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "features_range": {
                "x": [-100, 100],
                "y": [-100, 100],
                "vx": [-20, 20],
                "vy": [-20, 20]
            },
            "absolute": False,
            "order": "sorted"
        }
    }
    env = gym.make('highway-v0', config=config)
    obs, info = env.reset()
    print(obs)

```

(grayscale-image)=
## Grayscale image

The {py:class}`~highway_env.envs.common.observation.GrayscaleObservation` is a $W\times H$ grayscale image of the scene, where $W,H$ are set with the `observation_shape` parameter.
The RGB to grayscale conversion is a weighted sum, configured by the `weights` parameter. Several images can be stacked with the `stack_size` parameter, as is customary with image observations.

(grayscale-example-configuration)=

### Example configuration (grayscale image)

```{eval-rst}
.. jupyter-execute::
    :stderr:

    from matplotlib import pyplot as plt
    %matplotlib inline
    config = {
        "observation": {
            "type": "GrayscaleObservation",
            "observation_shape": (128, 64),
            "stack_size": 4,
            "weights": [0.2989, 0.5870, 0.1140],  # weights for RGB conversion
            "scaling": 1.75,
        },
        "policy_frequency": 2
    }
    env = gym.make('highway-v0', config=config)
    obs, info = env.reset()

    fig, axes = plt.subplots(ncols=4, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(obs[i, ...].T, cmap=plt.get_cmap('gray'))
    plt.show()
```

### Illustration of the stack mechanism

We illustrate the stack update by performing three steps in the environment.

```{eval-rst}
.. jupyter-execute::
    :stderr:

    for _ in range(3):
        obs, reward, done, truncated, info = env.step(env.unwrapped.action_type.actions_indexes["IDLE"])

        fig, axes = plt.subplots(ncols=4, figsize=(12, 5))
        for i, ax in enumerate(axes.flat):
            ax.imshow(obs[i, ...].T, cmap=plt.get_cmap('gray'))
    plt.show()
```

## Occupancy grid

The {py:class}`~highway_env.envs.common.observation.OccupancyGridObservation` is a $W\times H\times F$ array,
that represents a grid of shape $W\times H$ discretising the space $(X,Y)$ around the ego-vehicle in
uniform rectangle cells. Each cell is described by $F$ features, listed in the `"features"` configuration field.
The grid size and resolution is defined by the `grid_size` and `grid_steps` configuration fields.

For instance, the channel corresponding to the `presence` feature may look like this:

```{eval-rst}
.. table:: presence feature: one vehicle is close to the north, and one is farther to the east.

    ==  ==  ==  ==  ==
    0   0   0   0   0
    0   0   1   0   0
    0   0   0   0   1
    0   0   0   0   0
    0   0   0   0   0
    ==  ==  ==  ==  ==
```

The corresponding $v_x$ feature may look like this:

```{eval-rst}
.. table::  :math:`v_x` feature: the north vehicle drives at the same speed as the ego-vehicle, and the east vehicle a bit slower

    ==  ==  ==  ==  ==
    0   0   0   0   0
    0   0   0   0   0
    0   0   0   0   -0.1
    0   0   0   0   0
    0   0   0   0   0
    ==  ==  ==  ==  ==
```

### Example configuration (occupancy grid)

```python
"observation": {
    "type": "OccupancyGrid",
    "vehicles_count": 15,
    "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
    "features_range": {
        "x": [-100, 100],
        "y": [-100, 100],
        "vx": [-20, 20],
        "vy": [-20, 20]
    },
    "grid_size": [[-27.5, 27.5], [-27.5, 27.5]],
    "grid_step": [5, 5],
    "absolute": False
}
```

## Time to collision

The {py:class}`~highway_env.envs.common.observation.TimeToCollisionObservation` is a $V\times L\times H$ array, that represents the predicted time-to-collision of observed vehicles on the same road as the ego-vehicle.
These predictions are performed for $V$ different values of the ego-vehicle speed, $L$ lanes on the road around the current lane, and represented as one-hot encodings over $H$ discretised time values (bins).

The three dimensions are defined as follows:

- **Speeds ($V = 3$).** The speed values are not hardcoded: they are taken from the discrete `target_speeds` of the ego-vehicle, which is an {py:class}`~highway_env.vehicle.controller.MDPVehicle`. These are the speed levels reachable with the `FASTER` and `SLOWER` meta-actions, set through the `target_speeds` parameter of the {py:class}`~highway_env.envs.common.action.DiscreteMetaAction` action type (by default $20$, $25$ and $30$ m/s). A time-to-collision grid is computed for every target speed, then cropped to the 3 bins centred on the ego-vehicle's current `speed_index`: the middle bin is the target speed the ego-vehicle is currently tracking, and the other two are the next slower and faster target speeds. When the ego-vehicle is already at the lowest (or highest) target speed, the edge bin is repeated. Note that the ego-vehicle's actual `speed` may differ from its target speed while it is accelerating or braking.
- **Lanes ($L = 3$).** The left lane, the current lane and the right lane of the ego-vehicle. Lanes that do not exist (e.g. the left lane when driving on the leftmost lane) are filled with ones, i.e. treated as an imminent collision.
- **Time ($H$).** $H = \text{horizon} \times \text{policy\_frequency}$ bins, each one lasting $1 / \text{policy\_frequency}$ seconds. With the default `policy_frequency` of 1 Hz, each bin is 1s long.

Since the speed axis relies on the `target_speeds` of the ego-vehicle, this observation must be used with the {py:class}`~highway_env.envs.common.action.DiscreteMetaAction` action type.

For instance, consider a vehicle at 25m on the right-lane of the ego-vehicle and driving at 15 m/s. Using $V=3,\, L = 3\,H = 10$, with ego-speed of {$15$ m/s, $20$ m/s and $25$ m/s}, the predicted time-to-collisions are $\infty,\,5s,\,2.5s$ and the corresponding observation is

```{eval-rst}
.. table:: $15$ m/s

    ==  ==  ==  ==  ==  ==  ==  ==  ==  ==
    0   0   0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0   0   0
    ==  ==  ==  ==  ==  ==  ==  ==  ==  ==
```

```{eval-rst}
.. table:: $20$ m/s

    ==  ==  ==  ==  ==  ==  ==  ==  ==  ==
    0   0   0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0   0   0
    0   0   0   0   1   0   0   0   0   0
    ==  ==  ==  ==  ==  ==  ==  ==  ==  ==
```

```{eval-rst}
.. table:: $25$ m/s

    ==  ==  ==  ==  ==  ==  ==  ==  ==  ==
    0   0   0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0   0   0
    0   0   1   0   0   0   0   0   0   0
    ==  ==  ==  ==  ==  ==  ==  ==  ==  ==
```

The top row corresponds to the left-lane, the middle row corresponds to the lane where ego-vehicle is located, and the bottom row to the right-lane.

### Example configuration (time to collision)

```python
"observation": {
    "type": "TimeToCollision",
    "horizon": 10
},
"action": {
    "type": "DiscreteMetaAction",
    "target_speeds": [20, 25, 30]  # speed levels of the TTC grid, in m/s
},
```

## Lidar

The {py:class}`~highway_env.envs.common.observation.LidarObservation` divides the space around the vehicle into angular sectors, and returns an array with one row per angular sector and two columns:
  - distance to the nearest collidable object (vehicles or obstacles)
  - component of the objects's relative velocity along that direction

The angular sector of index 0 corresponds to an angle 0 (east), and then each index/sector increases the angle (south, west, north).

For example, for a grid of 8 cells, an obstacle 10 meters away in the south and moving towards the north at 1m/s would lead to the following observation:

```{eval-rst}
.. table:: the Lidar observation

    ===   ===
    0     0
    0     0
    10    -1
    0     0
    0     0
    0     0
    0     0
    0     0
    ===   ===
```

Here is an example of what the distance grid may look like in the parking env:

```{eval-rst}
.. jupyter-execute::
    :stderr:

    env = gym.make(
        'parking-v0',
        render_mode='rgb_array',
        config={
            "observation": {
                "type": "LidarObservation",
                "cells": 128,
            },
            "vehicles_count": 3,
        })
    env.reset()

    plt.imshow(env.render())
    plt.show()
```

You can configure the number of cells in the angular grid with the `cells` parameter, the maximum range with `maximum_range`, and if you enable `normalize`, then distances and relative speeds are both divided by the maximum range.


### Example configuration (lidar)

```python
"observation": {
    "type": "LidarObservation",
    "cells": 128,
    "maximum_range": 64,
    "normalize": True,
}
```

## LaneLidar
{py:class}`~highway_env.envs.common.observation.LaneLidarObservation`, a subclass of `LidarObservation`,  allows the agent to observe the distances to surrounding PolyLane borders as if they are walls. Instead using angular sector areas to detect nearby objects, singular rays are cast at regular intervals to detect the surrounding lane geometry.

Returns an array with one row per ray and two columns:
  - distance to the lane border along this ray
  - component of the relative velocity of the static lane border (negative of the ego-vehicle's velocity) along the direction of the ray


Here is an example of what the rays may look like in the random-road env:

```{eval-rst}
.. jupyter-execute::
    :stderr:

    env = gym.make(
        'random-road-v0',
        render_mode='rgb_array',
        config={
            "observation": {
                "type": "LaneLidarObservation",
            },
            "generation_params": {"target_num_endpoints": 10,}
        })
    env.reset()

    plt.imshow(env.render())
    plt.show()
```

### Example configuration (LaneLidar)

```python
"observation": {
    "type": "LaneLidarObservation",
    "cells": 128,
    "maximum_range": 64,
    "normalize": True,
}
```

```{note}
- LaneLidarObservation requires that the env uses a `PartitionedRoadNetwork` instead of a regular `RoadNetwork`.
- Lanes that are not PolyLanes are currently ignored by the rays.
```


## Navigation
{py:class}`~highway_env.envs.common.observation.NavigationObservation` directs the agent to the goal by providing the distance and relative heading to the next waypoint along the shortest path to the goal. If the agent strays off the calculated path, a new path is computed.

Returns a 3-element array:
- distance to the next waypoint
- cosine of the relative heading to the waypoint
- sine of the relative heading to the waypoint

If you enable `normalize`, then the distance to the next waypoint is divided by `distance_scale`.

### Example configuration (Navigation)
```python
"observation": {
    "type": "NavigationObservation",
    "normalize": True,
    "distance_scale": 200
}
```
```{note}
Requires that the ego-vehicle has a goal attribute
```

## RelativeGoal
{py:class}`~highway_env.envs.common.observation.RelativeGoalObservation` observes the position and heading of a goal parking spot relative to the ego-vehicle.

Returns a 4-element array:
- Longitudal body offset to the goal
- Lateral body offset to the goal
- Cosine of the heading offset between the parking spot and the ego-vehicle
- Sine of the heading offset between the parking spot and the ego-vehicle

If you enable `normalize`, the body offsets are divided by `distance_scale`.

### Example configuration (RelativeGoal)
```python
"observation": {
    "type": "RelativeGoalObservation",
    "normalize": True,
    "distance_scale": 200
}
```

```{note}
Requires that the ego-vehicle has a goal attribute
```


## KinematicsGoal
The {py:class}`~highway_env.envs.common.observation.KinematicsGoalObservation` is a goal-conditioned observation, used in the {ref}`parking <environments-parking>` environment.
It follows the format of goal-based environments, which is required by goal-conditioned algorithms such as Hindsight Experience Replay (HER).

Its observation space is a Gymnasium `Dict` space with three keys, each holding an array of the observed `features` of a single vehicle, divided by `scales`:
- `observation`: the features of the ego-vehicle;
- `achieved_goal`: the features of the ego-vehicle, i.e. the goal it has currently achieved;
- `desired_goal`: the features of the goal the ego-vehicle must reach.

```{note}
A `Dict` space has no `shape` attribute: `env.observation_space.shape` is `None`.
The shape of each component can be read with e.g. `env.observation_space["observation"].shape`.
To use an agent that expects a flat array instead, wrap the environment with Gymnasium's `FlattenObservation` wrapper, which concatenates the three components into a single `Box` space.
```

### Example configuration (KinematicsGoal)
```python
"observation": {
    "type": "KinematicsGoal",
    "features": ['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h'],
    "scales": [100, 100, 5, 5, 1, 1],
    "normalize": False
}
```

```{note}
Requires that the ego-vehicle has a goal attribute
```

## Dict
The {py:class}`~highway_env.envs.common.observation.DictObservation` composes several named observation types into a Gymnasium `Dict` space.

The environment then returns a dict of observations with those keys, which is the recommended way to combine heterogeneous sensors (for example lidar plus navigation).

### Example configuration (Dict)

```python
"observation": {
    "type": "DictObservation",
    "observation_configs": {
        "lane_lidar": {"type": "LaneLidarObservation"},
        "navigation": {"type": "NavigationObservation"},
        "relative_goal": {"type": "RelativeGoalObservation"},
        "lidar": {"type": "LidarObservation"},
    },
}
```


## API

```{eval-rst}
.. automodule:: highway_env.envs.common.observation
    :members:
```
