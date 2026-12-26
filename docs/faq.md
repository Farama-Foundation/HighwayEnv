(faq)=

# Frequently Asked Questions

This is a list of Frequently Asked Questions about HighwayEnv.  Feel free to
suggest new entries!

## When I try to make an environment, I get an error `gymnasium.error.NameNotFound: Environment highway doesn't exist.`

This is probably because you have not imported HighwayEnv yet. Importing HighwayEnv would automatically registers the environments.

```
import gymnasium as gym
import highway_env

gym.register_envs(highway_env)  # this is a no-op to satisfy linters & IDE
```

The last line has no effect, it's simply telling your IDE and/or linter that `highway_env` is actually being used!

## I try to train an agent using the Kinematics Observation and an MLP model, but the resulting policy is not optimal. Why?

I also tend to get reasonable but sub-optimal policies using this observation-model pair.
In {cite}`Leurent2019social`, we argued that a possible reason is that the MLP output depends on the order of
vehicles in the observation. Indeed, if the agent revisits a given scene but observes vehicles described in a different
order, it will see it as a novel state and will not be able to reuse past information. Thus, the agent struggles to
make use of its observation.

This can be addressed in two ways:

- Change the *model*, to use a permutation-invariant architecture which will not be sensitive to the vehicles order, such as *e.g.* {cite}`Qi2017pointnet` or {cite}`Leurent2019social`.

This example is implemented [here (DQN)](https://colab.research.google.com/github/Farama-Foundation/HighwayEnv/blob/main/scripts/intersection_social_dqn.ipynb) or [here (SB3's PPO)](https://github.com/Farama-Foundation/HighwayEnv/blob/main/scripts/sb3_highway_ppo_transformer.py).

- Change the *observation*. For example, the {ref}`Grayscale Image <grayscale-image>` does not depend on an ordering. In this case, a CNN model is more suitable than an MLP model.

This example is implemented [here (SB3's DQN)](https://github.com/Farama-Foundation/HighwayEnv/blob/main/scripts/sb3_highway_dqn_cnn.py).

(faq-uv-frozen)=
## How do I set up a development environment with pinned dependency versions?

We use [uv](https://docs.astral.sh/uv/) to manage development dependencies. The repository includes a `uv.lock` lockfile that pins exact dependency versions known to work together.

To install uv (if you don't have it already):

Install with [standalone installer](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer).

or

```bash
pip install uv
```

Then clone the repository and sync with frozen (lockfile-pinned) versions:

```bash
git clone https://github.com/Farama-Foundation/HighwayEnv
cd HighwayEnv
uv sync --frozen
```

This creates a virtual environment and installs the project with all its dependencies at the exact versions recorded in the lockfile. To also install test or docs dependencies:

```bash
uv sync --frozen --group test
uv sync --frozen --group docs
uv sync --frozen --group dev   # both test and docs
```

Then run commands through the managed environment with `uv run`:

```bash
uv run pytest
```

(faq-coverage)=
## What are the unit test coverage requirements for contributions?

Our CI runs two coverage checks on pull requests and pushes to `main` and `test/**` branches:

- **Total coverage** — the `highway_env` package must stay at **≥ 85%** line coverage.
- **Diff coverage** — lines you add or change in `highway_env/` must be **≥ 80%** covered by tests.

Diff coverage only applies to lines you add or modify in `highway_env/`; it does not require every legacy gap in the package to be filled in one PR. Total coverage guards the overall baseline.

Run the same checks locally before opening a PR:

```bash
just coverage                              # both checks (diff vs origin/main)
just coverage-total                        # ≥ 85% on highway_env
just coverage-diff                         # ≥ 80% on changed highway_env lines
just coverage-diff upstream                # diff vs upstream/main
just coverage-diff upstream my-feature     # diff vs upstream/my-feature
```

Pass `remote` and `branch` as positional arguments (`just coverage-diff upstream my-feature`). See [CONTRIBUTING.md](https://github.com/Farama-Foundation/HighwayEnv/blob/main/CONTRIBUTING.md#test-coverage) for the full contributor guide.

## My videos are too fast / have a low framerate.

This is because in gymnasium, a single video frame is generated at each call of `env.step(action)`. However, in HighwayEnv, the policy typically runs at a low-level frequency (e.g. 1 Hz) so that a long action (*e.g.* change lane) actually corresponds to several (typically, 15) simulation frames.
In order to also render these intermediate simulation frames, the following should be done:

```python
import gymnasium as gym

# Wrap the env by a RecordVideo wrapper
env = gym.make("highway-v0")
env = RecordVideo(env, video_folder="run",
              episode_trigger=lambda e: True)  # record all episodes

# Provide the video recorder to the wrapped environment
# so it can send it intermediate simulation frames.
env.unwrapped.set_record_video_wrapper(env)

# Record a video as usual
obs, info = env.reset()
done = truncated = False:
while not (done or truncated):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    env.render()
env.close()
```

## Why does a road drawn with matplotlib appear upside down compared to the rendered environment?

The renderer uses image coordinates: the $x$ axis points to the right and the $y$ axis points **down**. A lane with a negative $y$, such as the north entry of the roundabout, is therefore drawn at the top of the window. To get the same view in matplotlib, invert its $y$ axis with `plt.gca().invert_yaxis()`.

## With `ContinuousAction`, why are the actions not in `acceleration_range` and `steering_range`?

The action space is always $[-1, 1]$. {py:class}`~highway_env.envs.common.action.ContinuousAction` maps each value linearly to the configured range, before it is sent to the vehicle. The mapped values are available in `env.unwrapped.vehicle.action`:

```python
import gymnasium as gym
import numpy as np

env = gym.make("highway-v0", config={
    "action": {"type": "ContinuousAction", "acceleration_range": [-10, 8]}
})
env.reset()
env.step(np.array([1.0, 0.5], dtype=np.float32))
print(env.unwrapped.vehicle.action)  # {'acceleration': 8.0, 'steering': 0.39...}
```

## How should I choose `simulation_frequency` and `policy_frequency`?

One call of `env.step(action)` lasts `1 / policy_frequency` seconds of simulated time. It is split into `simulation_frequency // policy_frequency` physics steps. A lower `simulation_frequency` makes `env.step` faster and the physics less accurate. Two limits apply:

- `simulation_frequency` must be at least `policy_frequency`. Otherwise no physics step runs and the vehicles do not move.
- `duration` is in seconds for `highway-v0`. With `policy_frequency=0.01`, a single step lasts 100 seconds and can end the episode.

`highway-fast-v0` is a faster variant of `highway-v0`, with a lower simulation frequency and fewer vehicles.

## How long does a lane change take?

With {py:class}`~highway_env.envs.common.action.DiscreteMetaAction`, a lane change has no fixed duration. The {ref}`lateral controller <vehicle-controller>` reduces the distance to the target lane exponentially, with the time constant `TAU_LATERAL` (0.6 s by default). At 20 to 30 m/s, the vehicle comes within 0.2 m of the centre of a 4 m wide lane after about 1.5 s. The other vehicles use the same controller. With `ContinuousAction`, the duration only depends on the steering actions of the agent.

`KP_LATERAL` is computed from `TAU_LATERAL` when the class is defined. To change the duration, set `KP_LATERAL = 1 / tau` on the vehicle class.

## How can I make the other vehicles change lanes more often?

The other vehicles follow the {ref}`MOBIL model <vehicle-behavior>` and only change lanes if they gain enough acceleration. Lower this threshold in a subclass, and pass the import path of the subclass to the environment:

```python
# my_vehicles.py
from highway_env.vehicle.behavior import IDMVehicle


class FrequentLaneChangeVehicle(IDMVehicle):
    LANE_CHANGE_MIN_ACC_GAIN = 0.0  # [m/s2], 0.2 by default
```

```python
env = gym.make("highway-v0", config={
    "other_vehicles_type": "my_vehicles.FrequentLaneChangeVehicle"
})
```
