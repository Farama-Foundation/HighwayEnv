<a id="environments"></a>

# Environments

HighwayEnv includes the following eleven environments for autonomous driving decision-making. Each environment features configurable observations, actions, dynamics, and rewards — see [Configuring an environment](../quickstart.md#configuration) for details.

| Environment                                               | Description                                                              | Action type   |
|-----------------------------------------------------------|--------------------------------------------------------------------------|---------------|
| [Highway](highway.md#environments-highway)                | Drive fast on a multilane highway while avoiding collisions.             | Discrete      |
| [Merge](merge.md#environments-merge)                      | Merge onto a highway from an on-ramp through dense traffic.              | Discrete      |
| [Roundabout](roundabout.md#environments-roundabout)       | Navigate a roundabout with merging and exiting traffic.                  | Discrete      |
| [Parking](parking.md#environments-parking)                | Park in a given space with the correct heading (goal-conditioned).       | Continuous    |
| [Intersection](intersection.md#environments-intersection) | Cross an unsignalized intersection among other vehicles.                 | Discrete      |
| [Racetrack](racetrack.md#environments-racetrack)          | Follow a racetrack as fast as possible while staying on the road.        | Continuous    |
| [Lane Keeping](lane_keeping.md#environments-lane-keeping) | Steer to follow a sine-wave lane using bicycle dynamics.                 | Continuous    |
| [Two Way](two_way.md#environments-two-way)                | Overtake on a two-way road with oncoming traffic (risk management).      | Discrete      |
| [Exit](exit.md#environments-exit)                         | Navigate across lanes to reach a highway exit ramp.                      | Discrete      |
| [U-Turn](u_turn.md#environments-u-turn)                   | Overtake blocking vehicles through a double-lane U-turn.                 | Discrete      |
| [Random Road](random_road.md#environments-random-road)    | Navigate a procedurally generated road network to a goal (parking spot). | Continuous    |

All environments follow the [Gymnasium](https://gymnasium.farama.org/) API and are highly configurable via arguments specified in each environment’s documentation.
