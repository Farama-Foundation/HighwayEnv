<a id="dynamics"></a>

# Dynamics

The dynamics of every environment describes how vehicles move and behave through time.
There are two important sections that affect these dynamics: the description of the roads, and the vehicle physics and behavioral models.

## Roads

A [`Road`](road/road.md#highway_env.road.road.Road) is composed of a `RoadNetwork` and a list
of [`Vehicle`](vehicle/kinematics.md#highway_env.vehicle.kinematics.Vehicle).

* [Lane](road/lane.md)
* [Road](road/road.md)
* [Neighbour vehicles](road/neighbour_vehicles.md)
* [Road regulation](road/regulation.md)
* [Procedural Generation](road/procedural_generation.md)

## Vehicles

* [Kinematics](vehicle/kinematics.md)
* [Control](vehicle/controller.md)
* [Behavior](vehicle/behavior.md)
