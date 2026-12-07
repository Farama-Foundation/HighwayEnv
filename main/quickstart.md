<a id="quickstart"></a>

# Getting Started

## Making an environment

Here is a quick example of how to create an environment:

```ipython3
import gymnasium
import highway_env
from matplotlib import pyplot as plt
%matplotlib inline

env = gymnasium.make('highway-v0', render_mode='rgb_array')
env.reset()
for _ in range(3):
    action = env.unwrapped.action_type.actions_indexes["IDLE"]
    obs, reward, done, truncated, info = env.step(action)
    env.render()

plt.imshow(env.render())
plt.show()
```

```none
<Figure size 640x480 with 1 Axes>
```

![image](../jupyter_execute/quickstart_0_0.png)

### All the environments

Here is the list of all the environments available and their descriptions:

- [Highway](environments/highway.md#environments-highway)
- [Merge](environments/merge.md#environments-merge)
- [Roundabout](environments/roundabout.md#environments-roundabout)
- [Parking](environments/parking.md#environments-parking)
- [Intersection](environments/intersection.md#environments-intersection)
- [Racetrack](environments/racetrack.md#environments-racetrack)
- [Lane Keeping](environments/lane_keeping.md#environments-lane-keeping)
- [Two Way](environments/two_way.md#environments-two-way)
- [Exit](environments/exit.md#environments-exit)
- [U-Turn](environments/u_turn.md#environments-u-turn)
- [Random Road](environments/random_road.md#environments-random-road)

<a id="configuration"></a>

## Configuring an environment

The [observations](observations/index.md#observations), [actions](actions/index.md#actions), [dynamics](dynamics/index.md#dynamics) and [rewards](rewards/index.md#rewards)
of an environment are parametrized by a configuration, defined as a
`config` dictionary.

For example, the number of lanes can be changed with:

```ipython3
env = gymnasium.make(
  "highway-v0",
  config={"lanes_count": 2},
  render_mode='rgb_array',
)
env.reset()
plt.imshow(env.render())
plt.show()
```

```none
<Figure size 640x480 with 1 Axes>
```

![image](../jupyter_execute/quickstart_1_0.png)

After environment creation, the configuration can be accessed using the
`config` attribute.

```ipython3
import pprint

pprint.pprint(env.unwrapped.config)
```

```none
{'action': {'type': 'DiscreteMetaAction'},
 'centering_position': [0.3, 0.5],
 'collision_reward': -1,
 'controlled_vehicles': 1,
 'duration': 40,
 'ego_spacing': 2,
 'high_speed_reward': 0.4,
 'initial_lane_id': None,
 'lane_change_reward': 0,
 'lanes_count': 2,
 'manual_control': False,
 'neighbour_vehicles_connected_lanes': False,
 'normalize_reward': True,
 'observation': {'type': 'Kinematics'},
 'offroad_terminal': False,
 'offscreen_rendering': True,
 'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
 'policy_frequency': 1,
 'real_time_rendering': False,
 'render_agent': True,
 'reward_speed_range': [20, 30],
 'right_lane_reward': 0.1,
 'scaling': 5.5,
 'screen_height': 150,
 'screen_width': 600,
 'show_trajectories': False,
 'simulation_frequency': 15,
 'vehicles_count': 50,
 'vehicles_density': 1}
```

## Training an agent

Reinforcement Learning agents can be trained using libraries such as [eleurent/rl-agents](https://github.com/eleurent/rl-agents),
[openai/baselines](https://github.com/openai/baselines) or [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3).

Here is an example of SB3’s DQN implementation trained on `highway-fast-v0` with its default kinematics observation and an MLP model.

[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/sb3_highway_dqn.ipynb)

```python
import gymnasium
import highway_env
from stable_baselines3 import DQN

env = gymnasium.make("highway-fast-v0")
model = DQN('MlpPolicy', env,
              policy_kwargs=dict(net_arch=[256, 256]),
              learning_rate=5e-4,
              buffer_size=15000,
              learning_starts=200,
              batch_size=32,
              gamma=0.8,
              train_freq=1,
              gradient_steps=1,
              target_update_interval=50,
              verbose=1,
              tensorboard_log="highway_dqn/")
model.learn(int(2e4))
model.save("highway_dqn/model")

# Load and test saved model
model = DQN.load("highway_dqn/model")
while True:
  done = truncated = False
  obs, info = env.reset()
  while not (done or truncated):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    env.render()
```

A full run takes about 25mn on my laptop (fps=14). The following results are obtained:

![image](_static/animations/highway_fast_dqn.png)![image](_static/animations/highway_fast_dqn.gif)

#### NOTE
There are several ways to get better performances. For instance, [SB3 provides only vanilla Deep Q-Learning and has no extensions such as Double-DQN, Dueling-DQN and Prioritized Experience Replay](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html#notes).
However, [eleurent/rl-agents](https://github.com/eleurent/rl-agents)’s implementation of DQN does provide those extensions, which yields better results. Improvements can also be obtained by changing the observation type or the model, see the [FAQ](faq.md#faq).

## Examples on Google Colab

Several scripts and notebooks to train driving policies on `HighwayEnv` are available [on this page](https://github.com/Farama-Foundation/HighwayEnv/tree/master/scripts).
Here are a few of them:

Highway with image observations and a CNN model [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/sb3_highway_dqn_cnn.ipynb)
Train SB3’s DQN on `highway-fast-v0` , but using image observations and a CNN model for the value function.

Trajectory Planning on Highway [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/highway_planning.ipynb)
Plan a trajectory on `highway-v0` using the `OPD` [[HM08](bibliography/index.md#id5)] implementation from [eleurent/rl-agents](https://github.com/eleurent/rl-agents).

A Model-based Reinforcement Learning tutorial on Parking [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/parking_model_based.ipynb)
A tutorial written for [RLSS 2019](https://rlss.inria.fr/) and demonstrating the principle of model-based reinforcement learning on the `parking-v0` task.

Parking with Hindsight Experience Replay [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/parking_her.ipynb)
Train a goal-conditioned `parking-v0` policy using the `HER` [[AWR+17](bibliography/index.md#id6)] implementation from [stable-baselines](https://github.com/hill-a/stable-baselines).

Intersection with DQN and social attention [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/intersection_social_dqn.ipynb)
Train an `intersection-v0` crossing policy using the social attention architecture [[LM19](bibliography/index.md#id8)] and the DQN implementation from [eleurent/rl-agents](https://github.com/eleurent/rl-agents).
