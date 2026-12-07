<a id="road-regulation"></a>

# Road regulation

A [`RegulatedRoad`](#highway_env.road.regulation.RegulatedRoad) is a [`Road`](road.md#highway_env.road.road.Road) in which the behavior of vehicles take or give the right of way at an intersection based on the `priority` lane attribute.

On such a road, some rules are enforced:

- most of the time, vehicles behave as usual;
- however, they try to predict collisions with other vehicles through the `is_conflict_possible()` method;
- when it is the case, right of way is arbitrated through the [`respect_priorities()`](#highway_env.road.regulation.RegulatedRoad.respect_priorities) method, and the yielding vehicle target velocity is set to 0 until the conflict is resolved.

## API

### *class* highway_env.road.regulation.RegulatedRoad(network: RoadNetwork = None, vehicles: list[[Vehicle](../vehicle/kinematics.md#highway_env.vehicle.kinematics.Vehicle)] = None, obstacles: list[Obstacle] = None, np_random: RandomState = None, record_history: bool = False, neighbour_vehicles_connected_lanes: bool = False)

New road.

* **Parameters:**
  * **network** – the road network describing the lanes
  * **vehicles** – the vehicles driving on the road
  * **road_objects** – the objects on the road including obstacles and landmarks
  * **np_random** (*np.random.RandomState*) – a random number generator for vehicle behaviour
  * **record_history** – whether the recent trajectories of vehicles should be recorded for display
  * **neighbour_vehicles_connected_lanes** – whether to search connected lane segments for neighbours

#### step(dt: float) → None

Step the dynamics of each entity on the road.

* **Parameters:**
  **dt** – timestep [s]

#### enforce_road_rules() → None

Find conflicts and resolve them by assigning yielding vehicles and stopping them.

#### *static* respect_priorities(v1: [Vehicle](../vehicle/kinematics.md#highway_env.vehicle.kinematics.Vehicle), v2: [Vehicle](../vehicle/kinematics.md#highway_env.vehicle.kinematics.Vehicle)) → [Vehicle](../vehicle/kinematics.md#highway_env.vehicle.kinematics.Vehicle)

Resolve a conflict between two vehicles by determining who should yield

* **Parameters:**
  * **v1** – first vehicle
  * **v2** – second vehicle
* **Returns:**
  the yielding vehicle
