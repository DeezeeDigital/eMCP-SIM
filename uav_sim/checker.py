"""Geometric, clearance, energy, and sensor coverage feasibility validation engine."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any
import numpy as np

from uav_sim.models import (
    Terrain, ObstacleVolume, OperationalVolume,
    UAVSpecification, OpticalSensor, SearchArea
)
from uav_sim.trajectory import Trajectory, TrajectorySample
from uav_sim.coverage import CoverageResult, SensorCoverageSimulator


class ViolationType(str, Enum):
    TERRAIN_PROXIMITY = "TERRAIN_PROXIMITY"
    OBSTACLE_PROXIMITY = "OBSTACLE_PROXIMITY"
    NFZ_BREACH = "NFZ_BREACH"
    GEOFENCE_BREACH = "GEOFENCE_BREACH"
    BATTERY_DEPLETED = "BATTERY_DEPLETED"
    INSUFFICIENT_BATTERY_RESERVE = "INSUFFICIENT_BATTERY_RESERVE"
    INSUFFICIENT_SEARCH_COVERAGE = "INSUFFICIENT_SEARCH_COVERAGE"


@dataclass
class Violation:
    """Detailed record of a clearance, geofence, energy, or coverage violation."""
    violation_type: ViolationType
    t: float
    position: np.ndarray
    obstacle_name: str
    actual_distance: float
    required_distance: float
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.violation_type.value,
            "t": round(self.t, 3),
            "position": [round(float(c), 2) for c in self.position],
            "obstacle": self.obstacle_name,
            "actual_distance": round(self.actual_distance, 3),
            "required_distance": round(self.required_distance, 3),
            "description": self.description,
        }


@dataclass
class ClearanceCheckResult:
    """Outcome of obstacle and terrain clearance checks."""
    passed: bool
    buffer_distance: float
    min_distance_overall: float
    min_terrain_distance: float
    min_obstacle_distance: float
    violations: List[Violation] = field(default_factory=list)
    time_series: Optional[Dict[str, np.ndarray]] = None


@dataclass
class GeofenceCheckResult:
    """Outcome of operational volume containment check."""
    passed: bool
    min_boundary_margin: float  # Signed distance (negative indicates breach)
    violations: List[Violation] = field(default_factory=list)


@dataclass
class EnergyCheckResult:
    """Outcome of propulsion and battery energy consumption check."""
    passed: bool
    battery_capacity_joules: float
    battery_capacity_wh: float
    total_consumed_joules: float
    total_consumed_wh: float
    remaining_energy_joules: float
    remaining_energy_wh: float
    final_soc: float                # 0.0 - 1.0 (e.g. 0.75 = 75%)
    min_soc_observed: float
    reserve_ratio_target: float     # Required reserve margin (e.g. 0.20 = 20%)
    reserve_energy_wh: float
    violations: List[Violation] = field(default_factory=list)
    time_series: Optional[Dict[str, np.ndarray]] = None


@dataclass
class FeasibilityReport:
    """Comprehensive Pass/Fail geometric, energy, and sensor coverage report."""
    passed: bool
    trajectory_duration: float
    total_samples: int
    clearance: ClearanceCheckResult
    geofence: Optional[GeofenceCheckResult] = None
    energy: Optional[EnergyCheckResult] = None
    coverage: Optional[CoverageResult] = None
    coverage_violations: List[Violation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Generates a formatted text summary of the verification result."""
        status_str = "PASS" if self.passed else "FAIL"
        lines = [
            "=" * 65,
            f"  UAV MISSION FEASIBILITY & VALIDATION REPORT: [{status_str}]",
            "=" * 65,
            f"Trajectory Duration : {self.trajectory_duration:.2f} s",
            f"Total Samples Checked: {self.total_samples}",
            "",
            "1. SPATIAL CLEARANCE CHECK:",
            f"   - Status                 : {'PASS' if self.clearance.passed else 'FAIL'}",
            f"   - Required Buffer        : {self.clearance.buffer_distance:.2f} m",
            f"   - Min Distance Observed  : {self.clearance.min_distance_overall:.2f} m",
            f"   - Min Terrain Clearance  : {self.clearance.min_terrain_distance:.2f} m",
            f"   - Min Obstacle Clearance : {self.clearance.min_obstacle_distance:.2f} m",
            f"   - Total Clearance Alerts : {len(self.clearance.violations)}",
        ]

        if self.geofence is not None:
            lines.extend([
                "",
                "2. GEOFENCE ADHERENCE CHECK:",
                f"   - Status                 : {'PASS' if self.geofence.passed else 'FAIL'}",
                f"   - Min Boundary Margin    : {self.geofence.min_boundary_margin:.2f} m",
                f"   - Geofence Breaches      : {len(self.geofence.violations)}",
            ])

        if self.energy is not None:
            lines.extend([
                "",
                "3. PROPULSION & BATTERY ENERGY CHECK:",
                f"   - Status                 : {'PASS' if self.energy.passed else 'FAIL'}",
                f"   - Battery Capacity       : {self.energy.battery_capacity_wh:.2f} Wh ({self.energy.battery_capacity_joules:,.0f} J)",
                f"   - Energy Consumed        : {self.energy.total_consumed_wh:.2f} Wh ({self.energy.total_consumed_joules:,.0f} J)",
                f"   - Remaining Energy       : {self.energy.remaining_energy_wh:.2f} Wh ({self.energy.remaining_energy_joules:,.0f} J)",
                f"   - Final Battery SoC      : {self.energy.final_soc * 100:.1f} %",
                f"   - Reserve Target SoC     : {self.energy.reserve_ratio_target * 100:.1f} % (Reserve: {self.energy.reserve_energy_wh:.2f} Wh)",
                f"   - Total Energy Alerts    : {len(self.energy.violations)}",
            ])

        if self.coverage is not None:
            c = self.coverage
            lines.extend([
                "",
                "4. OPTICAL SENSOR & SEARCH AREA COVERAGE:",
                f"   - Status                     : {'PASS' if c.passed else 'FAIL'}",
                f"   - Total Terrain Surveyed     : {c.total_terrain_covered_m2:,.1f} m²",
            ])
            if c.search_area_m2 > 0:
                lines.extend([
                    f"   - Target Search Area         : {c.search_area_m2:,.1f} m²",
                    f"   - Search Area Covered        : {c.search_area_covered_m2:,.1f} m²",
                    f"   - Achieved Coverage          : {c.coverage_percentage:.2f} %",
                    f"   - Minimum Passing Percentage : {c.min_passing_percentage:.2f} % (Min Area: {c.min_coverage_area_required_m2:,.1f} m²)",
                ])

        if not self.passed:
            lines.append("")
            lines.append("VIOLATION HIGHLIGHTS (first up to 5):")
            all_violations = (
                self.clearance.violations
                + (self.geofence.violations if self.geofence else [])
                + (self.energy.violations if self.energy else [])
                + self.coverage_violations
            )
            for i, v in enumerate(all_violations[:5], 1):
                lines.append(
                    f"   [{i}] t={v.t:.2f}s pos=({v.position[0]:.1f}, {v.position[1]:.1f}, {v.position[2]:.1f}): "
                    f"{v.description} (dist/val={v.actual_distance:.2f}, req={v.required_distance:.2f})"
                )
            if len(all_violations) > 5:
                lines.append(f"   ... and {len(all_violations) - 5} more violations.")

        lines.append("=" * 65)
        return "\n".join(lines)


class SpatialClearanceChecker:
    """Validates 3D trajectory against operational boundaries, obstacles, energy, and sensor coverage."""

    def __init__(
        self,
        buffer_distance: float = 10.0,
        terrain: Optional[Terrain] = None,
        obstacles: Optional[List[ObstacleVolume]] = None,
        geofence: Optional[OperationalVolume] = None,
        uav_spec: Optional[UAVSpecification] = None,
        sensor: Optional[OpticalSensor] = None,
        search_area: Optional[SearchArea] = None,
        temporal_step: float = 0.05,
        spatial_step: float = 1.0,
    ):
        """
        Args:
            buffer_distance: Minimum allowed Euclidean distance to obstacles/terrain (meters).
            terrain: Digital elevation model (RasterDEM or TINMesh) or None.
            obstacles: List of 3D obstacle volumes (ExtrudedBuilding, NoFlyZone).
            geofence: 3D operational volume envelope, or None.
            uav_spec: UAV propulsion and energy specification, or None.
            sensor: OpticalSensor definition with square frustum projection.
            search_area: 2D designated geographical search area polygon.
            temporal_step: Time step (seconds) for sampling.
            spatial_step: Max spatial distance (meters) between adjacent verification points.
        """
        self.buffer_distance = float(buffer_distance)
        self.terrain = terrain
        self.obstacles = obstacles or []
        self.geofence = geofence
        self.uav_spec = uav_spec
        self.sensor = sensor
        self.search_area = search_area
        self.temporal_step = float(temporal_step)
        self.spatial_step = float(spatial_step)

    def check(self, trajectory: Trajectory) -> FeasibilityReport:
        """Run complete clearance, geofence, energy, and sensor coverage verification."""
        # 1. High-fidelity sampling along trajectory
        samples = trajectory.sample_spatial(max_step=self.spatial_step)

        # 2. Iterate through sampled points and verify criteria
        clearance_violations: List[Violation] = []
        geofence_violations: List[Violation] = []
        energy_violations: List[Violation] = []
        coverage_violations: List[Violation] = []

        min_overall_dist = np.inf
        min_terrain_dist = np.inf
        min_obstacle_dist = np.inf
        min_geofence_margin = np.inf

        # Recording for time-series / visualization
        times = []
        dists_terrain = []
        dists_obstacles = []
        dists_min = []

        # Energy tracking state
        has_energy = self.uav_spec is not None
        cap_joules = self.uav_spec.battery_capacity_joules if has_energy else 0.0
        consumed_joules = 0.0
        min_soc = 1.0

        ts_power = []
        ts_consumed_wh = []
        ts_remaining_wh = []
        ts_soc = []

        battery_depleted_flagged = False

        for i, sample in enumerate(samples):
            p = sample.position
            t = sample.t
            times.append(t)

            # --- Terrain Clearance Check ---
            curr_terrain_dist = np.inf
            if self.terrain is not None:
                curr_terrain_dist = self.terrain.distance_to_point(p)
                if curr_terrain_dist < min_terrain_dist:
                    min_terrain_dist = curr_terrain_dist

                if curr_terrain_dist < self.buffer_distance:
                    clearance_violations.append(
                        Violation(
                            violation_type=ViolationType.TERRAIN_PROXIMITY,
                            t=t,
                            position=p,
                            obstacle_name="Terrain Surface",
                            actual_distance=curr_terrain_dist,
                            required_distance=self.buffer_distance,
                            description=f"Terrain clearance {curr_terrain_dist:.2f}m < buffer {self.buffer_distance:.2f}m"
                        )
                    )

            # --- Obstacle Volumes Clearance Check ---
            curr_obs_dist = np.inf
            for obs in self.obstacles:
                d_obs = obs.distance_to_point(p)
                if d_obs < curr_obs_dist:
                    curr_obs_dist = d_obs
                if d_obs < min_obstacle_dist:
                    min_obstacle_dist = d_obs

                if d_obs < self.buffer_distance:
                    v_type = ViolationType.NFZ_BREACH if "NFZ" in obs.name else ViolationType.OBSTACLE_PROXIMITY
                    clearance_violations.append(
                        Violation(
                            violation_type=v_type,
                            t=t,
                            position=p,
                            obstacle_name=obs.name,
                            actual_distance=d_obs,
                            required_distance=self.buffer_distance,
                            description=f"Obstacle '{obs.name}' distance {d_obs:.2f}m < buffer {self.buffer_distance:.2f}m"
                        )
                    )

            step_min_dist = min(curr_terrain_dist, curr_obs_dist)
            if step_min_dist < min_overall_dist:
                min_overall_dist = step_min_dist

            dists_terrain.append(curr_terrain_dist)
            dists_obstacles.append(curr_obs_dist)
            dists_min.append(step_min_dist)

            # --- Geofence Adherence Check ---
            if self.geofence is not None:
                margin = self.geofence.distance_to_boundary(p)
                if margin < min_geofence_margin:
                    min_geofence_margin = margin

                if margin < 0.0 or not self.geofence.contains_point(p):
                    geofence_violations.append(
                        Violation(
                            violation_type=ViolationType.GEOFENCE_BREACH,
                            t=t,
                            position=p,
                            obstacle_name=self.geofence.name,
                            actual_distance=margin,
                            required_distance=0.0,
                            description=f"Trajectory breached operational geofence by {abs(margin):.2f}m"
                        )
                    )

            # --- Propulsion & Battery Energy Integration ---
            if has_energy:
                dt = (samples[i].t - samples[i-1].t) if i > 0 else 0.0
                vz = sample.velocity[2] if len(sample.velocity) > 2 else 0.0
                power_w = self.uav_spec.power_consumption(speed=sample.speed, vz=vz)
                consumed_joules += power_w * dt

                rem_joules = max(0.0, cap_joules - consumed_joules)
                soc = rem_joules / cap_joules
                if soc < min_soc:
                    min_soc = soc

                ts_power.append(power_w)
                ts_consumed_wh.append(consumed_joules / 3600.0)
                ts_remaining_wh.append(rem_joules / 3600.0)
                ts_soc.append(soc * 100.0)

                if consumed_joules >= cap_joules and not battery_depleted_flagged:
                    battery_depleted_flagged = True
                    energy_violations.append(
                        Violation(
                            violation_type=ViolationType.BATTERY_DEPLETED,
                            t=t,
                            position=p,
                            obstacle_name="Battery Power System",
                            actual_distance=0.0,
                            required_distance=self.uav_spec.reserve_energy_wh,
                            description=f"Battery completely depleted (0% SoC) at t={t:.2f}s"
                        )
                    )

        # 3. Post-mission Energy Reserve Verification
        energy_res = None
        if has_energy:
            rem_joules = max(0.0, cap_joules - consumed_joules)
            final_soc = rem_joules / cap_joules
            req_reserve_ratio = self.uav_spec.reserve_ratio

            if final_soc < req_reserve_ratio and not battery_depleted_flagged:
                last_sample = samples[-1]
                energy_violations.append(
                    Violation(
                        violation_type=ViolationType.INSUFFICIENT_BATTERY_RESERVE,
                        t=last_sample.t,
                        position=last_sample.position,
                        obstacle_name="Battery Power System",
                        actual_distance=final_soc * 100.0,
                        required_distance=req_reserve_ratio * 100.0,
                        description=(
                            f"Final battery SoC ({final_soc * 100:.1f}%) violates "
                            f"required reserve margin ({req_reserve_ratio * 100:.1f}%)"
                        )
                    )
                )

            energy_passed = (len(energy_violations) == 0)
            energy_res = EnergyCheckResult(
                passed=energy_passed,
                battery_capacity_joules=cap_joules,
                battery_capacity_wh=self.uav_spec.battery_capacity_wh,
                total_consumed_joules=consumed_joules,
                total_consumed_wh=consumed_joules / 3600.0,
                remaining_energy_joules=rem_joules,
                remaining_energy_wh=rem_joules / 3600.0,
                final_soc=float(final_soc),
                min_soc_observed=float(min_soc),
                reserve_ratio_target=req_reserve_ratio,
                reserve_energy_wh=self.uav_spec.reserve_energy_wh,
                violations=energy_violations,
                time_series={
                    "t": np.array(times),
                    "power_w": np.array(ts_power),
                    "consumed_wh": np.array(ts_consumed_wh),
                    "remaining_wh": np.array(ts_remaining_wh),
                    "soc_percent": np.array(ts_soc),
                }
            )

        # 4. Optical Sensor Surface Coverage Simulation
        coverage_res = None
        if self.sensor is not None:
            cov_sim = SensorCoverageSimulator(
                sensor=self.sensor,
                search_area=self.search_area,
                terrain=self.terrain
            )
            coverage_res = cov_sim.simulate_coverage(trajectory)

            if not coverage_res.passed and self.search_area is not None:
                coverage_violations.append(
                    Violation(
                        violation_type=ViolationType.INSUFFICIENT_SEARCH_COVERAGE,
                        t=trajectory.duration,
                        position=trajectory.position(trajectory.duration),
                        obstacle_name=self.search_area.name,
                        actual_distance=coverage_res.search_area_covered_m2,
                        required_distance=coverage_res.min_coverage_area_required_m2,
                        description=(
                            f"Search area coverage {coverage_res.search_area_covered_m2:,.1f} m² "
                            f"({coverage_res.coverage_percentage:.2f}%) fell below minimum passing "
                            f"percentage {coverage_res.min_passing_percentage:.2f}% "
                            f"(Min Area: {coverage_res.min_coverage_area_required_m2:,.1f} m²)"
                        )
                    )
                )

        # 5. Compile Clearance and Geofence Results
        clearance_passed = (len(clearance_violations) == 0)
        clearance_res = ClearanceCheckResult(
            passed=clearance_passed,
            buffer_distance=self.buffer_distance,
            min_distance_overall=float(min_overall_dist),
            min_terrain_distance=float(min_terrain_dist),
            min_obstacle_distance=float(min_obstacle_dist),
            violations=clearance_violations,
            time_series={
                "t": np.array(times),
                "terrain_distance": np.array(dists_terrain),
                "obstacle_distance": np.array(dists_obstacles),
                "min_distance": np.array(dists_min),
            }
        )

        geofence_res = None
        if self.geofence is not None:
            geofence_passed = (len(geofence_violations) == 0)
            geofence_res = GeofenceCheckResult(
                passed=geofence_passed,
                min_boundary_margin=float(min_geofence_margin),
                violations=geofence_violations,
            )

        overall_passed = (
            clearance_passed
            and (geofence_res is None or geofence_res.passed)
            and (energy_res is None or energy_res.passed)
            and (coverage_res is None or coverage_res.passed)
        )

        return FeasibilityReport(
            passed=overall_passed,
            trajectory_duration=trajectory.duration,
            total_samples=len(samples),
            clearance=clearance_res,
            geofence=geofence_res,
            energy=energy_res,
            coverage=coverage_res,
            coverage_violations=coverage_violations,
            metadata={
                "temporal_step": self.temporal_step,
                "spatial_step": self.spatial_step,
                "num_obstacles": len(self.obstacles),
                "has_terrain": self.terrain is not None,
                "has_geofence": self.geofence is not None,
                "has_energy_model": has_energy,
                "has_optical_sensor": self.sensor is not None,
                "has_search_area": self.search_area is not None,
            }
        )
