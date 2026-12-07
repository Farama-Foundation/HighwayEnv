<a id="rewards"></a>

# Rewards

The reward function is defined in the [`_reward()`](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv._reward) method, overloaded in every environment.

#### NOTE
The choice of an appropriate reward function that yields realistic optimal driving behaviour is a challenging problem, that we do not address in this project.
In particular, we do not wish to specify every single aspect of the expected driving behaviour inside the reward function, such as keeping a safe distance to the front vehicle.
Instead, we would rather only specify a reward function as simple and straightforward as possible in order to see adequate behaviour emerge from learning.
In this perspective, keeping a safe distance is optimal not for being directly rewarded but for robustness against the uncertain behaviour of the leading vehicle, which could brake at any time.

## Most environments

We generally focus on two features: a vehicle should

- progress quickly on the road;
- avoid collisions.

Thus, the reward function is often composed of a velocity term and a collision term:

$$

R(s,a) = a\frac{v - v_\min}{v_\max - v_\min} - b\,\text{collision}
$$

where $v,\,v_\min,\,v_\max$ are the current, minimum and maximum speed of the ego-vehicle respectively, and $a,\,b$ are two coefficients.

#### NOTE
Since the rewards must be bounded, and the optimal policy is invariant by scaling and shifting rewards, we choose to normalize them in the $[0, 1]$ range, by convention.
Normalizing rewards has also been observed to be practically beneficial in deep reinforcement learning [[MKS+15](../bibliography/index.md#id7)].
Note that we forbid negative rewards, since they may encourage the agent to prefer terminating an episode early (by causing a collision) rather than risking suffering a negative return if no satisfying trajectory can be found.

In most environments, the weight of the collision term can be configured through the `collision_reward` parameter.

Other weighted terms are available through the environment `config`, such as `high_speed_reward`, `right_lane_reward` and `lane_change_reward`; goal-based environments also use `goal_reward` (Exit) or `arrived_reward` (Intersection). When `normalize_reward` is enabled, the weighted sum is rescaled to the [0, 1] range.

## Goal environments

In the [Parking](../environments/parking.md#environments-parking) environment, however, the reward function must also specify the desired goal destination.
Thus, the velocity term is replaced by a weighted p-norm between the agent state and the goal state.

$$

R(s,a) = -\| s - s_g \|_{W,p}^p - b\,\text{collision}
$$

where $s = [x, y, v_x, v_y, \cos\psi, \sin\psi]$, $s_g = [x_g, y_g, 0, 0, \cos\psi_g, \sin\psi_g]$, and
$\|x\|_{W,p} = (\sum_i |W_i x_i|^p)^{1/p}$. We use a p-norm rather than an Euclidean norm in order to have a narrower spike of rewards at the goal.
