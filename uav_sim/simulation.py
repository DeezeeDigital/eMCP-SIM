"""High-level UAV Simulation orchestrating trajectory generation, geometric validation, energy, and sensor coverage."""

from __future__ import annotations
from typing import List, Optional, Dict, Any, Union
import numpy as np

from uav_sim.models import (
    Waypoint, Terrain, RasterDEM, TINMesh, ObstacleVolume,
    ExtrudedBuilding, NoFlyZone, OperationalVolume, UAVSpecification,
    OpticalSensor, SearchArea
)
from uav_sim.trajectory import Trajectory, BSplineTrajectory, DubinsAirplaneTrajectory
from uav_sim.checker import SpatialClearanceChecker, FeasibilityReport
from uav_sim.visualizer import plot_simulation_3d


class UAVSimulation:
    """End-to-end UAV Flight Path Geometric, Clearance, Energy, and Sensor Coverage Simulation.

    Validates that a 3D trajectory interpolated from sparse waypoints clears operational
    boundaries and physical obstacles, satisfies battery capacity constraints, and quantifies
    optical sensor coverage over search areas.
    """

    def __init__(
        self,
        waypoints: List[Waypoint],
        terrain: Optional[Terrain] = None,
        obstacles: Optional[List[ObstacleVolume]] = None,
        geofence: Optional[OperationalVolume] = None,
        uav_spec: Optional[UAVSpecification] = None,
        sensor: Optional[OpticalSensor] = None,
        search_area: Optional[SearchArea] = None,
        buffer_distance: float = 10.0,
        trajectory_type: str = "bspline",
        trajectory_params: Optional[Dict[str, Any]] = None,
        checker_params: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            waypoints: Ordered list of 3D waypoints (position, heading, velocity).
            terrain: Raster DEM or TIN mesh terrain model.
            obstacles: 3D extruded building footprints and NFZ polyhedra.
            geofence: 3D operational volume.
            uav_spec: UAV propulsion and battery energy model.
            sensor: OpticalSensor model with square frustum projection.
            search_area: 2D search area polygon to verify coverage percentage.
            buffer_distance: Required minimum clearance distance (m).
            trajectory_type: 'bspline' or 'dubins'.
            trajectory_params: Kwargs for trajectory generator.
            checker_params: Kwargs for SpatialClearanceChecker.
        """
        if len(waypoints) < 2:
            raise ValueError("At least 2 waypoints are required to simulate a flight path.")

        self.waypoints = waypoints
        self.terrain = terrain
        self.obstacles = obstacles or []
        self.geofence = geofence
        self.uav_spec = uav_spec
        self.sensor = sensor
        self.search_area = search_area
        self.buffer_distance = buffer_distance
        self.trajectory_type = trajectory_type.lower()
        self.trajectory_params = trajectory_params or {}
        self.checker_params = checker_params or {}

        self.trajectory: Optional[Trajectory] = None
        self.last_report: Optional[FeasibilityReport] = None

    def build_trajectory(self) -> Trajectory:
        """Interpolates sparse waypoints into continuous 3D path p(t) and psi(t)."""
        if self.trajectory_type == "bspline":
            degree = self.trajectory_params.get("degree", 3)
            constrain_endpoints = self.trajectory_params.get("constrain_endpoints", True)
            max_segment_length = self.trajectory_params.get("max_segment_length", 75.0)
            self.trajectory = BSplineTrajectory(
                self.waypoints,
                degree=degree,
                constrain_endpoints=constrain_endpoints,
                max_segment_length=max_segment_length,
            )
        elif self.trajectory_type in ("dubins", "dubins_airplane"):
            min_turn_radius = self.trajectory_params.get("min_turn_radius", 25.0)
            max_climb_angle = self.trajectory_params.get("max_climb_angle", np.radians(20.0))
            default_speed = self.trajectory_params.get("default_speed", self.waypoints[0].velocity)
            self.trajectory = DubinsAirplaneTrajectory(
                self.waypoints,
                min_turn_radius=min_turn_radius,
                max_climb_angle=max_climb_angle,
                default_speed=default_speed
            )
        else:
            raise ValueError(f"Unsupported trajectory type: '{self.trajectory_type}'. Choose 'bspline' or 'dubins'.")

        return self.trajectory

    def run_clearance_check(self) -> FeasibilityReport:
        """Executes geometric clearance, geofence adherence, energy, and sensor coverage verification."""
        if self.trajectory is None:
            self.build_trajectory()

        checker = SpatialClearanceChecker(
            buffer_distance=self.buffer_distance,
            terrain=self.terrain,
            obstacles=self.obstacles,
            geofence=self.geofence,
            uav_spec=self.uav_spec,
            sensor=self.sensor,
            search_area=self.search_area,
            **self.checker_params
        )

        self.last_report = checker.check(self.trajectory)
        return self.last_report

    def run(self) -> FeasibilityReport:
        """Runs the complete simulation pipeline: generation and validation."""
        self.build_trajectory()
        return self.run_clearance_check()

    def visualize(self, save_path: Optional[str] = None, title: Optional[str] = None):
        """Generates 3D and 2D visualization charts of the simulation."""
        if self.trajectory is None or self.last_report is None:
            self.run()

        chart_title = title or f"UAV Flight Simulation - Feasibility Check [{ 'PASS' if self.last_report.passed else 'FAIL' }]"
        return plot_simulation_3d(
            trajectory=self.trajectory,
            waypoints=self.waypoints,
            terrain=self.terrain,
            obstacles=self.obstacles,
            geofence=self.geofence,
            report=self.last_report,
            uav_spec=self.uav_spec,
            sensor=self.sensor,
            search_area=self.search_area,
            save_path=save_path,
            title=chart_title
        )
