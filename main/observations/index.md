<!-- py:currentmodule::highway_env.envs.common.observation -->

# Observations

For all environments, **several types of observations** can be used. They are defined in the
[`observation`](#module-highway_env.envs.common.observation) module.
Each environment comes with a *default* observation, which can be changed or customised using
[environment configurations](../quickstart.md#configuration). For instance,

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

#### NOTE
The `"type"` field in the observation configuration takes values defined in
`observation_factory()` (see source)

## Kinematics

The [`KinematicObservation`](#highway_env.envs.common.observation.KinematicObservation) is a $V\times F$ array that describes a
list of $V$ nearby vehicles by a set of features of size $F$, listed in the `"features"` configuration field.
For instance:

| Vehicle     | $x$   | $y$   | $v_x$   | $v_y$   |
|-------------|-------|-------|---------|---------|
| ego-vehicle | 5.0   | 4.0   | 15.0    | 0       |
| vehicle 1   | -10.0 | 4.0   | 12.0    | 0       |
| vehicle 2   | 13.0  | 8.0   | 13.5    | 0       |
| …           | …     | …     | …       | …       |
| vehicle V   | 22.2  | 10.5  | 18.0    | 0.5     |

#### NOTE
The ego-vehicle is always described in the first row. The default is ‘presence’, ‘x’, ‘y’, ‘vx’, ‘vy’, five features.

If configured with `normalize=True` (default), the observation is normalized within a fixed range, which gives for
the range [100, 100, 20, 20]:

| Vehicle     | $x$   | $y$   | $v_x$   | $v_y$   |
|-------------|-------|-------|---------|---------|
| ego-vehicle | 0.05  | 0.04  | 0.75    | 0       |
| vehicle 1   | -0.1  | 0.04  | 0.6     | 0       |
| vehicle 2   | 0.13  | 0.08  | 0.675   | 0       |
| …           | …     | …     | …       | …       |
| vehicle V   | 0.222 | 0.105 | 0.9     | 0.025   |

If configured with `absolute=False`, the coordinates are relative to the ego-vehicle, except for the ego-vehicle
which stays absolute.

| Vehicle     | $x$   | $y$   | $v_x$   | $v_y$   |
|-------------|-------|-------|---------|---------|
| ego-vehicle | 0.05  | 0.04  | 0.75    | 0       |
| vehicle 1   | -0.15 | 0     | -0.15   | 0       |
| vehicle 2   | 0.08  | 0.04  | -0.075  | 0       |
| …           | …     | …     | …       | …       |
| vehicle V   | 0.172 | 0.065 | 0.15    | 0.025   |

#### NOTE
The number $V$ of vehicles is constant and configured by the `vehicles_count` field, so that the
observation has a fixed size. If fewer vehicles than `vehicles_count` are observed, the last rows are placeholders
filled with zeros. The `presence` feature can be used to detect such cases, since it is set to 1 for any observed
vehicle and 0 for placeholders.

| Feature      | Description                                                         |
|--------------|---------------------------------------------------------------------|
| $presence$   | Disambiguate agents at 0 offset from non-existent agents.           |
| $x$          | World offset of ego vehicle or offset to ego vehicle on the x axis. |
| $y$          | World offset of ego vehicle or offset to ego vehicle on the y axis. |
| $vx$         | Velocity on the x axis of vehicle.                                  |
| $vy$         | Velocity on the y axis of vehicle.                                  |
| $heading$    | Heading of vehicle in radians.                                      |
| $cos_h$      | Trigonometric heading of vehicle.                                   |
| $sin_h$      | Trigonometric heading of vehicle.                                   |
| $cos_d$      | Trigonometric direction to the vehicle’s destination.               |
| $sin_d$      | Trigonometric direction to the vehicle’s destination.               |
| $long_{off}$ | Longitudinal offset to closest lane.                                |
| $lat_{off}$  | Lateral offset to closest lane.                                     |
| $ang_{off}$  | Angular offset to closest lane.                                     |

### Example configuration (kinematics)

```ipython3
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

```none
[[ 1.          1.          0.          1.          0.          1.
   0.        ]
 [ 1.          0.21481407  0.04       -0.19734375  0.          1.
   0.        ]
 [ 1.          0.40531707  0.12       -0.106385    0.          1.
   0.        ]
 [ 1.          0.5973365   0.04       -0.18281598  0.          1.
   0.        ]
 [ 1.          0.80114275  0.08       -0.06057813  0.          1.
   0.        ]
 [ 1.          1.          0.         -0.17292997  0.          1.
   0.        ]
 [ 1.          1.          0.         -0.14703406  0.          1.
   0.        ]
 [ 1.          1.          0.12       -0.07960418  0.          1.
   0.        ]
 [ 1.          1.          0.         -0.16792297  0.          1.
   0.        ]
 [ 1.          1.          0.04       -0.19693892  0.          1.
   0.        ]
 [ 0.          0.          0.          0.          0.          0.
   0.        ]
 [ 0.          0.          0.          0.          0.          0.
   0.        ]
 [ 0.          0.          0.          0.          0.          0.
   0.        ]
 [ 0.          0.          0.          0.          0.          0.
   0.        ]
 [ 0.          0.          0.          0.          0.          0.
   0.        ]]
```

<a id="grayscale-image"></a>

## Grayscale image

The [`GrayscaleObservation`](#highway_env.envs.common.observation.GrayscaleObservation) is a $W\times H$ grayscale image of the scene, where $W,H$ are set with the `observation_shape` parameter.
The RGB to grayscale conversion is a weighted sum, configured by the `weights` parameter. Several images can be stacked with the `stack_size` parameter, as is customary with image observations.

<a id="grayscale-example-configuration"></a>

### Example configuration (grayscale image)

```ipython3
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

```none
<Figure size 1200x500 with 4 Axes>
```

![image](../jupyter_execute/observations/index_1_0.png)

### Illustration of the stack mechanism

We illustrate the stack update by performing three steps in the environment.

```ipython3
for _ in range(3):
    obs, reward, done, truncated, info = env.step(env.unwrapped.action_type.actions_indexes["IDLE"])

    fig, axes = plt.subplots(ncols=4, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(obs[i, ...].T, cmap=plt.get_cmap('gray'))
plt.show()
```

```none
<Figure size 1200x500 with 4 Axes>
```

![image](../jupyter_execute/observations/index_2_0.png)
```none
<Figure size 1200x500 with 4 Axes>
```

![image](../jupyter_execute/observations/index_2_1.png)
```none
<Figure size 1200x500 with 4 Axes>
```

![image](../jupyter_execute/observations/index_2_2.png)

## Occupancy grid

The [`OccupancyGridObservation`](#highway_env.envs.common.observation.OccupancyGridObservation) is a $W\times H\times F$ array,
that represents a grid of shape $W\times H$ discretising the space $(X,Y)$ around the ego-vehicle in
uniform rectangle cells. Each cell is described by $F$ features, listed in the `"features"` configuration field.
The grid size and resolution is defined by the `grid_size` and `grid_steps` configuration fields.

For instance, the channel corresponding to the `presence` feature may look like this:

#### presence feature: one vehicle is close to the north, and one is farther to the east.

|   0 |   0 |   0 |   0 |   0 |
|-----|-----|-----|-----|-----|
|   0 |   0 |   1 |   0 |   0 |
|   0 |   0 |   0 |   0 |   1 |
|   0 |   0 |   0 |   0 |   0 |
|   0 |   0 |   0 |   0 |   0 |

The corresponding $v_x$ feature may look like this:

#### $v_x$ feature: the north vehicle drives at the same speed as the ego-vehicle, and the east vehicle a bit slower

|   0 |   0 |   0 |   0 |    0 |
|-----|-----|-----|-----|------|
|   0 |   0 |   0 |   0 |  0   |
|   0 |   0 |   0 |   0 | -0.1 |
|   0 |   0 |   0 |   0 |  0   |
|   0 |   0 |   0 |   0 |  0   |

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

The [`TimeToCollisionObservation`](#highway_env.envs.common.observation.TimeToCollisionObservation) is a $V\times L\times H$ array, that represents the predicted time-to-collision of observed vehicles on the same road as the ego-vehicle.
These predictions are performed for $V$ different values of the ego-vehicle speed, $L$ lanes on the road around the current lane, and represented as one-hot encodings over $H$ discretised time values (bins).

The three dimensions are defined as follows:

- **Speeds ($V = 3$).** The speed values are not hardcoded: they are taken from the discrete `target_speeds` of the ego-vehicle, which is an [`MDPVehicle`](../dynamics/vehicle/controller.md#highway_env.vehicle.controller.MDPVehicle). These are the speed levels reachable with the `FASTER` and `SLOWER` meta-actions, set through the `target_speeds` parameter of the [`DiscreteMetaAction`](../actions/index.md#highway_env.envs.common.action.DiscreteMetaAction) action type (by default $20$, $25$ and $30$ m/s). A time-to-collision grid is computed for every target speed, then cropped to the 3 bins centred on the ego-vehicle’s current `speed_index`: the middle bin is the target speed the ego-vehicle is currently tracking, and the other two are the next slower and faster target speeds. When the ego-vehicle is already at the lowest (or highest) target speed, the edge bin is repeated. Note that the ego-vehicle’s actual `speed` may differ from its target speed while it is accelerating or braking.
- **Lanes ($L = 3$).** The left lane, the current lane and the right lane of the ego-vehicle. Lanes that do not exist (e.g. the left lane when driving on the leftmost lane) are filled with ones, i.e. treated as an imminent collision.
- **Time ($H$).** $H = \text{horizon} \times \text{policy\_frequency}$ bins, each one lasting $1 / \text{policy\_frequency}$ seconds. With the default `policy_frequency` of 1 Hz, each bin is 1s long.

Since the speed axis relies on the `target_speeds` of the ego-vehicle, this observation must be used with the [`DiscreteMetaAction`](../actions/index.md#highway_env.envs.common.action.DiscreteMetaAction) action type.

For instance, consider a vehicle at 25m on the right-lane of the ego-vehicle and driving at 15 m/s. Using $V=3,\, L = 3\,H = 10$, with ego-speed of {$15$ m/s, $20$ m/s and $25$ m/s}, the predicted time-to-collisions are $\infty,\,5s,\,2.5s$ and the corresponding observation is

#### $15$ m/s

|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |

#### $20$ m/s

|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
|   0 |   0 |   0 |   0 |   1 |   0 |   0 |   0 |   0 |   0 |

#### $25$ m/s

|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
|   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
|   0 |   0 |   1 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |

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

The [`LidarObservation`](#highway_env.envs.common.observation.LidarObservation) divides the space around the vehicle into angular sectors, and returns an array with one row per angular sector and two columns:

- distance to the nearest collidable object (vehicles or obstacles)
- component of the objects’s relative velocity along that direction

The angular sector of index 0 corresponds to an angle 0 (east), and then each index/sector increases the angle (south, west, north).

For example, for a grid of 8 cells, an obstacle 10 meters away in the south and moving towards the north at 1m/s would lead to the following observation:

#### the Lidar observation

|   0 |   0 |
|-----|-----|
|   0 |   0 |
|  10 |  -1 |
|   0 |   0 |
|   0 |   0 |
|   0 |   0 |
|   0 |   0 |
|   0 |   0 |

Here is an example of what the distance grid may look like in the parking env:

```ipython3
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

```none
<Figure size 640x480 with 1 Axes>
```

![image](../jupyter_execute/observations/index_3_0.png)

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

[`LaneLidarObservation`](#highway_env.envs.common.observation.LaneLidarObservation), a subclass of `LidarObservation`,  allows the agent to observe the distances to surrounding PolyLane borders as if they are walls. Instead using angular sector areas to detect nearby objects, singular rays are cast at regular intervals to detect the surrounding lane geometry.

Returns an array with one row per ray and two columns:

- distance to the lane border along this ray
- component of the relative velocity of the static lane border (negative of the ego-vehicle’s velocity) along the direction of the ray

Here is an example of what the rays may look like in the random-road env:

```ipython3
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

```none
/home/runner/work/HighwayEnv/HighwayEnv/.venv/lib/python3.14/site-packages/gymnasium/envs/registration.py:735: HighwayEnvExperimentalWarning: [31mhighway_env.envs:[0m The environment [<class 'highway_env.envs.random_road_env.RandomRoadEnv'>] is not yet stable in current version of HighwayEnv (1.12.2), expect breaking change in behaviour or API design.
  env = env_creator(**env_spec_kwargs)
```

```none
<Figure size 640x480 with 1 Axes>
```

![image](../jupyter_execute/observations/index_4_1.png)

### Example configuration (LaneLidar)

```python
"observation": {
    "type": "LaneLidarObservation",
    "cells": 128,
    "maximum_range": 64,
    "normalize": True,
}
```

#### NOTE
- LaneLidarObservation requires that the env uses a `PartitionedRoadNetwork` instead of a regular `RoadNetwork`.
- Lanes that are not PolyLanes are currently ignored by the rays.

## Navigation

[`NavigationObservation`](#highway_env.envs.common.observation.NavigationObservation) directs the agent to the goal by providing the distance and relative heading to the next waypoint along the shortest path to the goal. If the agent strays off the calculated path, a new path is computed.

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

#### NOTE
Requires that the ego-vehicle has a goal attribute

## RelativeGoal

[`RelativeGoalObservation`](#highway_env.envs.common.observation.RelativeGoalObservation) observes the position and heading of a goal parking spot relative to the ego-vehicle.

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

#### NOTE
Requires that the ego-vehicle has a goal attribute

## KinematicsGoal

The [`KinematicsGoalObservation`](#highway_env.envs.common.observation.KinematicsGoalObservation) is a goal-conditioned observation, used in the [parking](../environments/parking.md#environments-parking) environment.
It follows the format of goal-based environments, which is required by goal-conditioned algorithms such as Hindsight Experience Replay (HER).

Its observation space is a Gymnasium `Dict` space with three keys, each holding an array of the observed `features` of a single vehicle, divided by `scales`:

- `observation`: the features of the ego-vehicle;
- `achieved_goal`: the features of the ego-vehicle, i.e. the goal it has currently achieved;
- `desired_goal`: the features of the goal the ego-vehicle must reach.

#### NOTE
A `Dict` space has no `shape` attribute: `env.observation_space.shape` is `None`.
The shape of each component can be read with e.g. `env.observation_space["observation"].shape`.
To use an agent that expects a flat array instead, wrap the environment with Gymnasium’s `FlattenObservation` wrapper, which concatenates the three components into a single `Box` space.

### Example configuration (KinematicsGoal)

```python
"observation": {
    "type": "KinematicsGoal",
    "features": ['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h'],
    "scales": [100, 100, 5, 5, 1, 1],
    "normalize": False
}
```

#### NOTE
Requires that the ego-vehicle has a goal attribute

## Dict

The [`DictObservation`](#highway_env.envs.common.observation.DictObservation) composes several named observation types into a Gymnasium `Dict` space.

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

### *class* highway_env.envs.common.observation.GrayscaleObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), observation_shape: tuple[int, int], stack_size: int, weights: list[float], scaling: float | None = None, centering_position: list[float] | None = None, \*\*kwargs)

An observation class that collects directly what the simulator renders.

Also stacks the collected frames as in the nature DQN.
The observation shape is C x W x H.

Specific keys are expected in the configuration dictionary passed.
Example of observation dictionary in the environment config:

```default
"observation": {
    "type": "GrayscaleObservation",
    "observation_shape": (84, 84)
    "stack_size": 4,
    "weights": [0.2989, 0.5870, 0.1140],  # weights for RGB conversion,
}
```

#### space() → Box

Get the observation space.

#### observe() → ndarray

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.TimeToCollisionObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), horizon: int = 10, \*\*kwargs)

Observe the predicted time-to-collision with other vehicles.

The observation is an array of shape (3, 3, horizon \* policy_frequency) with axes SPEED x LANES x TIME:

- SPEED: three of the observer vehicle’s discrete `target_speeds` (see
  [`MDPVehicle`](../dynamics/vehicle/controller.md#highway_env.vehicle.controller.MDPVehicle)), centred on its current `speed_index`.
  The edge bin is repeated when the vehicle is at its lowest or highest target speed.
- LANES: the left, current and right lanes of the observer vehicle. Lanes outside of the road are
  filled with ones.
- TIME: time bins of duration 1 / policy_frequency seconds.

Since it relies on `target_speeds`, this observation requires the `DiscreteMetaAction` action type.

* **Parameters:**
  * **env** – the environment to observe
  * **horizon** – the time horizon of the predictions, in seconds

#### space() → Space

Get the observation space.

#### observe() → ndarray

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.KinematicObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), features: list[str] | None = None, vehicles_count: int = 5, features_range: dict[str, list[float]] | None = None, absolute: bool = False, order: str = 'sorted', normalize: bool = True, clip: bool = True, see_behind: bool = False, observe_intentions: bool = False, include_obstacles: bool = True, \*\*kwargs)

Observe the kinematics of nearby vehicles.

* **Parameters:**
  * **env** – The environment to observe
  * **features** – Names of features used in the observation
  * **vehicles_count** – Number of observed vehicles
  * **features_range** – a dict mapping a feature name to [min, max] values
  * **absolute** – Use absolute coordinates
  * **order** – Order of observed vehicles. Values: sorted, shuffled
  * **normalize** – Should the observation be normalized
  * **clip** – Should the value be clipped in the desired range
  * **see_behind** – Should the observation contains the vehicles behind
  * **observe_intentions** – Observe the destinations of other vehicles

#### space() → Box

Get the observation space.

#### normalize_obs(df: DataFrame) → DataFrame

Normalize the observation values.

For now, assume that the road is straight along the x axis.
:param Dataframe df: observation data

#### observe() → ndarray

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.OccupancyGridObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), features: list[str] | None = None, grid_size: tuple[tuple[float, float], tuple[float, float]] | None = None, grid_step: tuple[float, float] | None = None, features_range: dict[str, list[float]] | None = None, absolute: bool = False, align_to_vehicle_axes: bool = False, clip: bool = True, as_image: bool = False, \*\*kwargs)

Observe an occupancy grid of nearby vehicles.

* **Parameters:**
  * **env** – The environment to observe
  * **features** – Names of features used in the observation
  * **grid_size** – real world size of the grid [[min_x, max_x], [min_y, max_y]]
  * **grid_step** – steps between two cells of the grid [step_x, step_y]
  * **features_range** – a dict mapping a feature name to [min, max] values
  * **absolute** – use absolute or relative coordinates
  * **align_to_vehicle_axes** – if True, the grid axes are aligned with vehicle axes. Else, they are aligned
    with world axes.
  * **clip** – clip the observation in [-1, 1]

#### space() → Box

Get the observation space.

#### normalize(df: DataFrame) → DataFrame

Normalize the observation values.

For now, assume that the road is straight along the x axis.
:param Dataframe df: observation data

#### observe() → ndarray

Get an observation of the environment state.

#### pos_to_index(position: ndarray | Sequence[float], relative: bool = False) → tuple[int, int]

Convert a world position to a grid cell index

If align_to_vehicle_axes the cells are in the vehicle’s frame, otherwise in the world frame.

* **Parameters:**
  * **position** – a world position
  * **relative** – whether the position is already relative to the observer’s position
* **Returns:**
  the pair (i,j) of the cell index

#### fill_road_layer_by_lanes(layer_index: int, lane_perception_distance: float = 100) → None

A layer to encode the onroad (1) / offroad (0) information

Here, we iterate over lanes and regularly placed waypoints on these lanes to fill the corresponding cells.
This approach is faster if the grid is large and the road network is small.

* **Parameters:**
  * **layer_index** – index of the layer in the grid
  * **lane_perception_distance** – lanes are rendered +/- this distance from vehicle location

#### fill_road_layer_by_cell(layer_index) → None

A layer to encode the onroad (1) / offroad (0) information

In this implementation, we iterate the grid cells and check whether the corresponding world position
at the center of the cell is onroad/offroad. This approach is faster if the grid is small and the road network large.

### *class* highway_env.envs.common.observation.KinematicsGoalObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), scales: list[float], \*\*kwargs)

* **Parameters:**
  * **env** – The environment to observe
  * **features** – Names of features used in the observation
  * **vehicles_count** – Number of observed vehicles
  * **features_range** – a dict mapping a feature name to [min, max] values
  * **absolute** – Use absolute coordinates
  * **order** – Order of observed vehicles. Values: sorted, shuffled
  * **normalize** – Should the observation be normalized
  * **clip** – Should the value be clipped in the desired range
  * **see_behind** – Should the observation contains the vehicles behind
  * **observe_intentions** – Observe the destinations of other vehicles

#### space() → spaces.Dict[str, spaces.Box]

Get the observation space.

#### observe() → dict[str, ndarray]

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.TupleObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), observation_configs: list[dict], \*\*kwargs)

Compose several unnamed observation types into a tuple.

#### space() → Tuple

Get the observation space.

#### observe() → tuple

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.DictObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), observation_configs: dict[str, dict], \*\*kwargs)

Compose several named observation types into a dict.

#### space() → Dict

Get the observation space.

#### observe() → dict[str, Any]

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.ExitObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), features: list[str] | None = None, vehicles_count: int = 5, features_range: dict[str, list[float]] | None = None, absolute: bool = False, order: str = 'sorted', normalize: bool = True, clip: bool = True, see_behind: bool = False, observe_intentions: bool = False, include_obstacles: bool = True, \*\*kwargs)

Specific to exit_env, observe the distance to the next exit lane as part of a KinematicObservation.

* **Parameters:**
  * **env** – The environment to observe
  * **features** – Names of features used in the observation
  * **vehicles_count** – Number of observed vehicles
  * **features_range** – a dict mapping a feature name to [min, max] values
  * **absolute** – Use absolute coordinates
  * **order** – Order of observed vehicles. Values: sorted, shuffled
  * **normalize** – Should the observation be normalized
  * **clip** – Should the value be clipped in the desired range
  * **see_behind** – Should the observation contains the vehicles behind
  * **observe_intentions** – Observe the destinations of other vehicles

#### observe() → ndarray

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.LidarObservation(env, cells: int = 16, maximum_range: float = 60, normalize: bool = True, \*\*kwargs)

Observe nearby vehicles and solid objects by simulating a LiDAR sensor array.

This observation type divides the space around the vehicle into angular sectors,
and returns an array with one row per angular sector and two columns:
- distance to the nearest collidable object (vehicles or obstacles)
- component of the objects’s relative velocity along that direction

The angular sector of index 0 corresponds to an angle 0 (east), and then each
index/sector increases the angle (east, south, west, north).

* **Parameters:**
  * **env** – The environment to observe
  * **cells** – Number of angular sectors
  * **maximum_range** – Maximum sensor range
  * **normalize** – Divide distance and relative speed by `maximum_range`

#### space() → Box

Get the observation space.

#### observe() → ndarray

Get an observation of the environment state.

### *class* highway_env.envs.common.observation.LaneLidarObservation(env, cells: int = 16, maximum_range: float = 60, normalize: bool = True, \*\*kwargs)

Allows the agent to directly observe the surrounding lane borders
as if they were walls.

Requires a PartitionedRoadNetwork.
Ignores non-PolyLanes.

* **Parameters:**
  * **env** – The environment to observe
  * **cells** – Number of angular sectors
  * **maximum_range** – Maximum sensor range
  * **normalize** – Divide distance and relative speed by `maximum_range`

#### trace(origin: ndarray, origin_velocity: ndarray) → ndarray

Casts rays to observe distances to lanes.

### *class* highway_env.envs.common.observation.NavigationObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), normalize=True, distance_scale=100, \*\*kwargs)

Directs the agent to the next waypoint along the shortest path to the goal.

[distance_to_waypoint, cos(delta_heading), sin(delta_heading)]

#### space() → Box

Get the observation space.

#### observe() → ndarray

Get an observation of the environment state.

#### create_new_path() → None

Computes the shortest path from our start lane to the goal lane

#### get_waypoint() → ndarray

Computes the waypoint that denotes which path
to take at an intersection

#### update_next_node() → None

Computes which intersection to drive towards next.

### *class* highway_env.envs.common.observation.RelativeGoalObservation(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), normalize: bool = True, distance_scale: float = 100.0, \*\*kwargs)

Observes the position and heading of a goal parking spot
relative to the agent’s own position and heading.

[longitudinal offset, lateral offset, cos(delta_heading), sin(delta_heading)]

observer_vehicle must have a .goal attribute
(a RoadObject with .position and .heading)

* **Parameters:**
  * **normalize** – if True, divide positional offsets by position_scale
  * **position_scale** – normalization divisor for dx_body and dy_body

#### space() → Box

Get the observation space.

#### observe() → ndarray

Get an observation of the environment state.
