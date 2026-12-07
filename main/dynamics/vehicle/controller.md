<a id="vehicle-controller"></a>

# Control

The [`ControlledVehicle`](#highway_env.vehicle.controller.ControlledVehicle) class implements a low-level controller on top of a [`Vehicle`](kinematics.md#highway_env.vehicle.kinematics.Vehicle), allowing to track a given target speed and follow a target lane.
The controls are computed when calling the [`act()`](#highway_env.vehicle.controller.ControlledVehicle.act) method.

## Longitudinal controller

The longitudinal controller is a simple proportional controller:

$$

a = K_p(v_r - v),
$$

where

- $a$ is the vehicle acceleration (throttle);
- $v$ is the vehicle velocity;
- $v_r$ is the reference velocity;
- $K_p$ is the controller proportional gain, implemented as `KP_A`.

It is implemented in the [`speed_control()`](#highway_env.vehicle.controller.ControlledVehicle.speed_control) method.

## Lateral controller

The lateral controller is a simple proportional-derivative controller, combined with some non-linearities that invert those of the [kinematics model](kinematics.md#vehicle-kinematics).

### Position control

$$

v_{\text{lat},r} &= -K_{p,\text{lat}} \Delta_{\text{lat}}, \\ \Delta \psi_{r} &= \arcsin \left(\frac{v_{\text{lat},r}}{v}\right),
$$

### Heading control

$$

\psi_r &= \psi_L + \Delta \psi_{r}, \\ \dot{\psi}_r &= K_{p,\psi} (\psi_r - \psi), \\ \delta &= \arcsin \left(\frac{1}{2} \frac{l}{v} \dot{\psi}_r\right), \\
$$

where

- $\Delta_{\text{lat}}$ is the lateral position of the vehicle with respect to the lane center-line;
- $v_{\text{lat},r}$ is the lateral velocity command;
- $\Delta \psi_{r}$ is a heading variation to apply the lateral velocity command;
- $\psi_L$ is the lane heading (at some lookahead position to anticipate turns);
- $\psi_r$ is the target heading to follow the lane heading and position;
- $\dot{\psi}_r$ is the yaw rate command;
- $\delta$ is the front wheels angle control;
- $K_{p,\text{lat}}$ and $K_{p,\psi}$ are the position and heading control gains.

It is implemented in the [`steering_control()`](#highway_env.vehicle.controller.ControlledVehicle.steering_control) method.

## API

### *class* highway_env.vehicle.controller.ControlledVehicle(road: [Road](../road/road.md#highway_env.road.road.Road), position: ndarray | Sequence[float], heading: float = 0, speed: float = 0, target_lane_index: tuple[str, str, int] = None, target_speed: float = None, route: list[tuple[str, str, int]] = None)

A vehicle piloted by two low-level controller, allowing high-level actions such as cruise control and lane changes.

- The longitudinal controller is a speed controller;
- The lateral controller is a heading controller cascaded with a lateral position controller.

* **Parameters:**
  * **road** – the road instance where the object is placed in
  * **position** – cartesian position of object in the surface
  * **heading** – the angle from positive direction of horizontal axis
  * **speed** – cartesian speed of object in the surface

#### target_speed *: float*

Desired velocity.

#### *classmethod* create_from(vehicle: [ControlledVehicle](#highway_env.vehicle.controller.ControlledVehicle)) → [ControlledVehicle](#highway_env.vehicle.controller.ControlledVehicle)

Create a new vehicle from an existing one.

The vehicle dynamics and target dynamics are copied, other properties are default.

* **Parameters:**
  **vehicle** – a vehicle
* **Returns:**
  a new vehicle at the same dynamical state

#### plan_route_to(destination: str) → [ControlledVehicle](#highway_env.vehicle.controller.ControlledVehicle)

Plan a route to a destination in the road network

* **Parameters:**
  **destination** – a node in the road network

#### act(action: dict | str = None) → None

Perform a high-level action to change the desired lane or speed.

- If a high-level action is provided, update the target speed and lane;
- then, perform longitudinal and lateral control.

* **Parameters:**
  **action** – a high-level action

#### follow_road() → None

At the end of a lane, automatically switch to a next one.

#### steering_control(target_lane_index: tuple[str, str, int]) → float

Steer the vehicle to follow the center of an given lane.

1. Lateral position is controlled by a proportional controller yielding a lateral speed command
2. Lateral speed command is converted to a heading reference
3. Heading is controlled by a proportional controller yielding a heading rate command
4. Heading rate command is converted to a steering angle

* **Parameters:**
  **target_lane_index** – index of the lane to follow
* **Returns:**
  a steering wheel angle command [rad]

#### speed_control(target_speed: float) → float

Control the speed of the vehicle.

Using a simple proportional controller.

* **Parameters:**
  **target_speed** – the desired speed
* **Returns:**
  an acceleration command [m/s2]

#### get_routes_at_intersection() → List[list[tuple[str, str, int]]]

Get the list of routes that can be followed at the next intersection.

#### set_route_at_intersection(\_to: int) → None

Set the road to be followed at the next intersection.

Erase current planned route.

* **Parameters:**
  **\_to** – index of the road to follow at next intersection, in the road network

#### predict_trajectory_constant_speed(times: ndarray) → Tuple[List[ndarray], List[float]]

Predict the future positions of the vehicle along its planned route, under constant speed

* **Parameters:**
  **times** – timesteps of prediction
* **Returns:**
  positions, headings

### *class* highway_env.vehicle.controller.MDPVehicle(road: [Road](../road/road.md#highway_env.road.road.Road), position: List[float], heading: float = 0, speed: float = 0, target_lane_index: tuple[str, str, int] | None = None, target_speed: float | None = None, target_speeds: ndarray | Sequence[float] | None = None, route: list[tuple[str, str, int]] | None = None)

A controlled vehicle with a specified discrete range of allowed target speeds.

Initializes an MDPVehicle

* **Parameters:**
  * **road** – the road on which the vehicle is driving
  * **position** – its position
  * **heading** – its heading angle
  * **speed** – its speed
  * **target_lane_index** – the index of the lane it is following
  * **target_speed** – the speed it is tracking
  * **target_speeds** – the discrete list of speeds the vehicle is able to track, through faster/slower actions
  * **route** – the planned route of the vehicle, to handle intersections

#### DEFAULT_TARGET_SPEEDS *= array([20., 25., 30.])*

#### act(action: dict | str = None) → None

Perform a high-level action.

- If the action is a speed change, choose speed from the allowed discrete range.
- Else, forward action to the ControlledVehicle handler.

* **Parameters:**
  **action** – a high-level action

#### index_to_speed(index: int) → float

Convert an index among allowed speeds to its corresponding speed

* **Parameters:**
  **index** – the speed index []
* **Returns:**
  the corresponding speed [m/s]

#### speed_to_index(speed: float) → int

Find the index of the closest speed allowed to a given speed.

Assumes a uniform list of target speeds to avoid searching for the closest target speed

* **Parameters:**
  **speed** – an input speed [m/s]
* **Returns:**
  the index of the closest speed allowed []

#### *classmethod* speed_to_index_default(speed: float) → int

Find the index of the closest speed allowed to a given speed.

Assumes a uniform list of target speeds to avoid searching for the closest target speed

* **Parameters:**
  **speed** – an input speed [m/s]
* **Returns:**
  the index of the closest speed allowed []

#### predict_trajectory(actions: List, action_duration: float, trajectory_timestep: float, dt: float) → List[[ControlledVehicle](#highway_env.vehicle.controller.ControlledVehicle)]

Predict the future trajectory of the vehicle given a sequence of actions.

* **Parameters:**
  * **actions** – a sequence of future actions.
  * **action_duration** – the duration of each action.
  * **trajectory_timestep** – the duration between each save of the vehicle state.
  * **dt** – the timestep of the simulation
* **Returns:**
  the sequence of future states
