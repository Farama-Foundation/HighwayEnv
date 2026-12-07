<!-- py:currentmodule::highway_env.envs.common.graphics -->

# Graphics

Environment rendering is done with [pygame community edition](https://pyga.me), a maintained fork of the original [pygame](https://github.com/pygame/pygame) library.

## Render modes

#### WARNING
Since v1.12, `offscreen_rendering` defaults to `None` and is derived from `render_mode`.
Previously, users would manually set `offscreen_rendering=True` for headless rendering.
The associated `OFFSCREEN_RENDERING` environment variable is also deprecated & ignored.

HighwayEnv follows [Gymnasium’s convention](https://gymnasium.farama.org/main/api/env/#gymnasium.Env.render) for `render_mode`:

```python
import gymnasium as gym

# No rendering (fastest, for training with no visual information)
env = gym.make("highway-v0")

# Pixel array (for recording or pixel-based observations)
env = gym.make("highway-v0", render_mode="rgb_array")

# Visual window (for human viewing, render as fast as possible)
env = gym.make("highway-v0", render_mode="human")

# Visual window (for human viewing, at pre-set framerate)
env = gym.make("highway-v0", render_mode="human", config={"real_time_rendering": True})
```

| `render_mode`   | Default window   | `render()` returns   | Auto-renders on step/reset   |
|-----------------|------------------|----------------------|------------------------------|
| `None`          | No               | `None` (warns)       | No                           |
| `"rgb_array"`   | No               | `np.ndarray (H,W,3)` | No                           |
| `"human"`       | Yes              | `None`               | Yes                          |

## Rendering configuration

The following config keys control rendering behavior. When `offscreen_rendering` is left as `None` (default), it would be derived from `render_mode`:

| Config key            | Default                                 | Window                           |
|-----------------------|-----------------------------------------|----------------------------------|
| `offscreen_rendering` | `False` for `"human"`, `True` otherwise | No when `True`, Yes when `False` |
| `real_time_rendering` | `False`                                 | N/A                              |
- **`offscreen_rendering`**: When `True`, no pygame display window is created. Drawing is done to an off-screen surface only. Useful for headless servers or when you only need pixel arrays.
- **`real_time_rendering`**: When `True`, the display is synced to render at `simulation_frequency` frames per second so that simulations play at real-time speed. Only has an effect when a window is shown (i.e. `render_mode="human"` or `offscreen_rendering=False`).

These can be explicitly overridden in config when needed:

```python
# rgb_array mode but also show a window (e.g. for debugging)
env = gym.make("highway-v0", render_mode="rgb_array", config={"offscreen_rendering": False})
```

## Window configuration

A window is created at the first call of `env.render()`. Its dimensions can be configured:

```python
env = gym.make(
    "roundabout-v0",
    render_mode="human",
    config={
        "screen_width": 640,
        "screen_height": 480
    }
)
env.reset()
env.render()
```

## World surface

The simulation is rendered in a `RoadSurface` pygame surface, which defines the location and zoom of the rendered location.
By default, the rendered area is always centered on the ego-vehicle.
Its initial scale and offset can be set with the `"scaling"` and `"centering_position"` configurations, and can also be
updated during simulation using the O,L keys and K,M keys, respectively.

## Scene graphics

- Roads are rendered in the [`RoadGraphics`](#highway_env.road.graphics.RoadGraphics) class.
- Vehicles are rendered in the `VehicleGraphics` class.

## API

### *class* highway_env.envs.common.graphics.EnvViewer(env: [AbstractEnv](../make_your_own.md#highway_env.envs.common.abstract.AbstractEnv), config: dict | None = None)

A viewer to render a highway driving environment.

#### set_agent_display(agent_display: Callable) → None

Set a display callback provided by an agent

So that they can render their behaviour on a dedicated agent surface, or even on the simulation surface.

* **Parameters:**
  **agent_display** – a callback provided by the agent to display on surfaces

#### set_agent_action_sequence(actions: list[Action]) → None

Set the sequence of actions chosen by the agent, so that it can be displayed

* **Parameters:**
  **actions** – list of action, following the env’s action space specification

#### handle_events() → None

Handle pygame events by forwarding them to the display and environment vehicle.

#### display() → None

Display the road and vehicles on a pygame window.

#### get_image() → ndarray

The rendered image as a rgb array.

Gymnasium’s channel convention is H x W x C

#### window_position() → ndarray

the world position of the center of the displayed window.

#### close() → None

Close the pygame window.

<a id="module-highway_env.road.graphics"></a>

### *class* highway_env.road.graphics.WorldSurface(size: tuple[int, int], flags: object, surf: Surface)

A pygame Surface implementing a local coordinate system so that we can move and zoom in the displayed area.

#### pix(length: float) → int

Convert a distance [m] to pixels [px].

* **Parameters:**
  **length** – the input distance [m]
* **Returns:**
  the corresponding size [px]

#### pos2pix(x: float, y: float) → tuple[int, int]

Convert two world coordinates [m] into a position in the surface [px]

* **Parameters:**
  * **x** – x world coordinate [m]
  * **y** – y world coordinate [m]
* **Returns:**
  the coordinates of the corresponding pixel [px]

#### vec2pix(vec: Tuple[float, float] | ndarray) → tuple[int, int]

Convert a world position [m] into a position in the surface [px].

* **Parameters:**
  **vec** – a world position [m]
* **Returns:**
  the coordinates of the corresponding pixel [px]

#### is_visible(vec: Tuple[float, float] | ndarray, margin: int = 50) → bool

Is a position visible in the surface?
:param vec: a position
:param margin: margins around the frame to test for visibility
:return: whether the position is visible

#### move_display_window_to(position: Tuple[float, float] | ndarray) → None

Set the origin of the displayed area to center on a given world position.

* **Parameters:**
  **position** – a world position [m]

#### handle_event(event: Event) → None

Handle pygame events for moving and zooming in the displayed area.

* **Parameters:**
  **event** – a pygame event

### *class* highway_env.road.graphics.LaneGraphics

A visualization of a lane.

#### STRIPE_SPACING *: float* *= 4.33*

Offset between stripes [m]

#### STRIPE_LENGTH *: float* *= 3*

Length of a stripe [m]

#### STRIPE_WIDTH *: float* *= 0.3*

Width of a stripe [m]

#### *classmethod* display(lane: [AbstractLane](../dynamics/road/lane.md#highway_env.road.lane.AbstractLane), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface)) → None

Display a lane on a surface.

* **Parameters:**
  * **lane** – the lane to be displayed
  * **surface** – the pygame surface

#### *classmethod* striped_line(lane: [AbstractLane](../dynamics/road/lane.md#highway_env.road.lane.AbstractLane), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), stripes_count: int, longitudinal: float, side: int) → None

Draw a striped line on one side of a lane, on a surface.

* **Parameters:**
  * **lane** – the lane
  * **surface** – the pygame surface
  * **stripes_count** – the number of stripes to draw
  * **longitudinal** – the longitudinal position of the first stripe [m]
  * **side** – which side of the road to draw [0:left, 1:right]

#### *classmethod* continuous_curve(lane: [AbstractLane](../dynamics/road/lane.md#highway_env.road.lane.AbstractLane), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), stripes_count: int, longitudinal: float, side: int) → None

Draw a striped line on one side of a lane, on a surface.

* **Parameters:**
  * **lane** – the lane
  * **surface** – the pygame surface
  * **stripes_count** – the number of stripes to draw
  * **longitudinal** – the longitudinal position of the first stripe [m]
  * **side** – which side of the road to draw [0:left, 1:right]

#### *classmethod* continuous_line(lane: [AbstractLane](../dynamics/road/lane.md#highway_env.road.lane.AbstractLane), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), stripes_count: int, longitudinal: float, side: int) → None

Draw a continuous line on one side of a lane, on a surface.

* **Parameters:**
  * **lane** – the lane
  * **surface** – the pygame surface
  * **stripes_count** – the number of stripes that would be drawn if the line was striped
  * **longitudinal** – the longitudinal position of the start of the line [m]
  * **side** – which side of the road to draw [0:left, 1:right]

#### *classmethod* draw_stripes(lane: [AbstractLane](../dynamics/road/lane.md#highway_env.road.lane.AbstractLane), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), starts: list[float], ends: list[float], lats: list[float]) → None

Draw a set of stripes along a lane.

* **Parameters:**
  * **lane** – the lane
  * **surface** – the surface to draw on
  * **starts** – a list of starting longitudinal positions for each stripe [m]
  * **ends** – a list of ending longitudinal positions for each stripe [m]
  * **lats** – a list of lateral positions for each stripe [m]

### *class* highway_env.road.graphics.RoadGraphics

A visualization of a road lanes and vehicles.

#### *static* display(road: [Road](../dynamics/road/road.md#highway_env.road.road.Road), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface)) → None

Display the road lanes on a surface.

* **Parameters:**
  * **road** – the road to be displayed
  * **surface** – the pygame surface

#### *static* display_traffic(road: [Road](../dynamics/road/road.md#highway_env.road.road.Road), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), simulation_frequency: int = 15, offscreen: bool = False) → None

Display the road vehicles on a surface.

* **Parameters:**
  * **road** – the road to be displayed
  * **surface** – the pygame surface
  * **simulation_frequency** – simulation frequency
  * **offscreen** – render without displaying on a screen

#### *static* display_road_objects(road: [Road](../dynamics/road/road.md#highway_env.road.road.Road), surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), offscreen: bool = False) → None

Display the road objects on a surface.

* **Parameters:**
  * **road** – the road to be displayed
  * **surface** – the pygame surface
  * **offscreen** – whether the rendering should be done offscreen or not

### *class* highway_env.road.graphics.RoadObjectGraphics

A visualization of objects on the road.

#### *classmethod* display(object_: RoadObject, surface: [WorldSurface](#highway_env.road.graphics.WorldSurface), transparent: bool = False, offscreen: bool = False)

Display a road objects on a pygame surface.

The objects is represented as a colored rotated rectangle

* **Parameters:**
  * **object** – the vehicle to be drawn
  * **surface** – the surface to draw the object on
  * **transparent** – whether the object should be drawn slightly transparent
  * **offscreen** – whether the rendering should be done offscreen or not

#### *static* blit_rotate(surf: Surface, image: Surface, pos: ndarray | Sequence[float], angle: float, origin_pos: ndarray | Sequence[float] = None, show_rect: bool = False) → None

Many thanks to [https://stackoverflow.com/a/54714144](https://stackoverflow.com/a/54714144).
