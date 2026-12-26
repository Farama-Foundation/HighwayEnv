import time

import numpy as np
import pytest

from highway_env.road.generation.generator import default_params, generate_random_lanes
from highway_env.road.lane import AbstractLane, PolyLane
from highway_env.road.partitioned_road import PartitionedRoadNetwork
from highway_env.road.road import LineType, RoadNetwork


TRIALS = 100


@pytest.mark.parametrize("target_num_endpoints", [2, 4, 8, 16, 32, 64, 128, 256])
def test_partitioned_road_network(target_num_endpoints, monkeypatch):
    pytest.importorskip("noise")
    generation_params = default_params()
    generation_params["disable_prints"] = True
    generation_params["target_num_endpoints"] = target_num_endpoints
    lanes = generate_random_lanes(np.random.default_rng(), generation_params)
    regular_net = create_regular_network(lanes)
    partitioned_net = create_partitioned_network(lanes)

    rng = np.random.default_rng()
    # Choosing random centerpoints of random lanes
    positions = [rng.choice(rng.choice(lanes).points) for _ in range(TRIALS)]

    # In small networks the lookups take nearly the same time, so only the large ones are timed
    if target_num_endpoints >= 128:
        assert measure_time(partitioned_net, positions) < measure_time(
            regular_net, positions
        ), "get_closest_index under PartitionedRoadNetwork was not faster than regular RoadNetwork"

    num_evaluated_lanes = 0
    distance_with_heading = AbstractLane.distance_with_heading

    def counting_distance(self, *args, **kwargs):
        nonlocal num_evaluated_lanes
        num_evaluated_lanes += 1
        return distance_with_heading(self, *args, **kwargs)

    monkeypatch.setattr(AbstractLane, "distance_with_heading", counting_distance)
    for position in positions:
        num_evaluated_lanes = 0
        regular_net.get_closest_lane_index(position, 0)
        num_regular = num_evaluated_lanes
        num_evaluated_lanes = 0
        partitioned_net.get_closest_lane_index(position, 0)
        assert 0 < num_evaluated_lanes < num_regular


def measure_time(net, positions):
    start_time = time.perf_counter()
    for position in positions:
        net.get_closest_lane_index(position, 0)
    return time.perf_counter() - start_time


def create_partitioned_network(lanes) -> PartitionedRoadNetwork:
    net = PartitionedRoadNetwork(partition_gridsize=100)

    for lane in lanes:
        real_lane = PolyLane(
            lane_points=lane.points,
            left_boundary_points=lane.left_points,
            right_boundary_points=lane.right_points,
            line_types=(LineType.CONTINUOUS, LineType.CONTINUOUS),
        )
        net.add_lane_bidirectional(lane.start, lane.end, real_lane)

    return net


def create_regular_network(lanes) -> RoadNetwork:
    net = RoadNetwork()

    for lane in lanes:
        real_lane = PolyLane(
            lane_points=lane.points,
            left_boundary_points=lane.left_points,
            right_boundary_points=lane.right_points,
            line_types=(LineType.CONTINUOUS, LineType.CONTINUOUS),
        )
        net.add_lane_bidirectional(lane.start, lane.end, real_lane)

    return net
