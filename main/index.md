![Highway](_static/animations/highway-env.gif)

**HighwayEnv** is a collection of [Gymnasium](https://gymnasium.farama.org/) environments for decision-making in autonomous driving. It features various driving scenarios such as highway cruising, merging, intersection crossing, parking, car racing, and more — all with configurable observations, actions, dynamics, and rewards:

```python
import gymnasium as gym
import highway_env

gym.register_envs(highway_env)

# Initialise the environment
env = gym.make("highway-v0", config={"lanes_count": 3}, render_mode="human")

# Reset the environment to generate the first observation
obs, info = env.reset()
for _ in range(1000):
    # this is where you would insert your policy
    action = env.action_space.sample()

    # step (transition) through the environment with the action
    # receiving the next observation, reward and if the episode has terminated or truncated
    obs, reward, terminated, truncated, info = env.step(action)

    # If the episode has ended then we can reset to start a new episode
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

This documentation provides:

1. A [quick start guide](quickstart.md#quickstart) describing the environments and how to get started;
2. A description of the available [environments](environments/index.md#environments) and their configuration options;
3. A [detailed guide](user_guide.md#user-guide) covering the nuts and bolts of the project, and how *you* can contribute.

<a id="index-how-to-cite-this-work"></a>

# How to cite this work?

If you use this package, please consider citing it with this piece of
BibTeX:

```bibtex
@misc{highway-env,
  author = {Leurent, Edouard},
  title = {An Environment for Autonomous Driving Decision-Making},
  year = {2018},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Farama-Foundation/HighwayEnv}},
}
```
