"""UAV Flight Path Simulation, Clearance, Energy, and Sensor Coverage Verification Package."""

from uav_sim.models import (
    Waypoint,
    UAVSpecification,
    OpticalSensor,
    SearchArea,
    Terrain,
    RasterDEM,
    TINMesh,
    ObstacleVolume,
    ExtrudedBuilding,
    NoFlyZone,
    OperationalVolume,
)
from uav_sim.trajectory import (
    Trajectory,
    TrajectorySample,
    BSplineTrajectory,
    DubinsAirplaneTrajectory,
)
from uav_sim.coverage import (
    CoverageResult,
    SensorCoverageSimulator,
)
from uav_sim.checker import (
    SpatialClearanceChecker,
    FeasibilityReport,
    ClearanceCheckResult,
    GeofenceCheckResult,
    EnergyCheckResult,
    Violation,
    ViolationType,
)
from uav_sim.visualizer import plot_simulation_3d
from uav_sim.simulation import UAVSimulation

__all__ = [
    "Waypoint",
    "UAVSpecification",
    "OpticalSensor",
    "SearchArea",
    "Terrain",
    "RasterDEM",
    "TINMesh",
    "ObstacleVolume",
    "ExtrudedBuilding",
    "NoFlyZone",
    "OperationalVolume",
    "Trajectory",
    "TrajectorySample",
    "BSplineTrajectory",
    "DubinsAirplaneTrajectory",
    "CoverageResult",
    "SensorCoverageSimulator",
    "SpatialClearanceChecker",
    "FeasibilityReport",
    "ClearanceCheckResult",
    "GeofenceCheckResult",
    "EnergyCheckResult",
    "Violation",
    "ViolationType",
    "plot_simulation_3d",
    "UAVSimulation",
]
