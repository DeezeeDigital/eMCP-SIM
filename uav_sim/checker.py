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
    per_obstacle_min_distances: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    min_terrain_location: Optional[Dict[str, Any]] = None


@dataclass
class GeofenceCheckResult:
    """Outcome of operational volume containment check."""
    passed: bool
    min_boundary_margin: float  # Signed distance (negative indicates breach)
    violations: List[Violation] = field(default_factory=list)
    worst_breach: Optional[Dict[str, Any]] = None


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
    trajectory_bounds: Optional[Dict[str, List[float]]] = None
    coverage_telemetry: Dict[str, Any] = field(default_factory=dict)

    def to_telemetry_dict(self) -> Dict[str, Any]:
        """Returns structured, per-domain factual telemetry for downstream diagnosis."""
        # Worst violation per obstacle/terrain
        worst_clearance: Dict[str, Dict[str, Any]] = {}
        for v in self.clearance.violations:
            existing = worst_clearance.get(v.obstacle_name)
            if existing is None or v.actual_distance < existing["actual_distance"]:
                worst_clearance[v.obstacle_name] = v.to_dict()

        clearance_dict: Dict[str, Any] = {
            "passed": self.clearance.passed,
            "buffer_distance_m": round(float(self.clearance.buffer_distance), 2),
            "min_distance_overall_m": round(float(self.clearance.min_distance_overall), 2)
            if np.isfinite(self.clearance.min_distance_overall)
            else None,
            "min_terrain_distance_m": round(float(self.clearance.min_terrain_distance), 2)
            if np.isfinite(self.clearance.min_terrain_distance)
            else None,
            "min_obstacle_distance_m": round(float(self.clearance.min_obstacle_distance), 2)
            if np.isfinite(self.clearance.min_obstacle_distance)
            else None,
            "per_obstacle_min_distances": self.clearance.per_obstacle_min_distances,
            "min_terrain_location": self.clearance.min_terrain_location,
            "violation_count": len(self.clearance.violations),
            "worst_violations_by_obstacle": worst_clearance,
        }

        geofence_dict: Optional[Dict[str, Any]] = None
        if self.geofence is not None:
            geofence_dict = {
                "passed": self.geofence.passed,
                "min_boundary_margin_m": round(float(self.geofence.min_boundary_margin), 2)
                if np.isfinite(self.geofence.min_boundary_margin)
                else None,
                "breach_count": len(self.geofence.violations),
                "worst_breach": self.geofence.worst_breach,
                "first_breach": self.geofence.violations[0].to_dict() if self.geofence.violations else None,
            }

        energy_dict: Optional[Dict[str, Any]] = None
        if self.energy is not None:
            energy_dict = {
                "passed": self.energy.passed,
                "battery_capacity_wh": round(float(self.energy.battery_capacity_wh), 2),
                "consumed_wh": round(float(self.energy.total_consumed_wh), 2),
                "remaining_wh": round(float(self.energy.remaining_energy_wh), 2),
                "final_soc_pct": round(float(self.energy.final_soc * 100.0), 2),
                "reserve_target_pct": round(float(self.energy.reserve_ratio_target * 100.0), 2),
                "violations": [v.to_dict() for v in self.energy.violations],
            }

        coverage_dict: Optional[Dict[str, Any]] = None
        if self.coverage is not None:
            coverage_dict = self.coverage.to_dict()
            if self.coverage_telemetry:
                coverage_dict.update(self.coverage_telemetry)

        return {
            "passed": self.passed,
            "trajectory_duration_s": round(float(self.trajectory_duration), 2),
            "total_samples": int(self.total_samples),
            "trajectory_bounds_m": self.trajectory_bounds,
            "clearance": clearance_dict,
            "geofence": geofence_dict,
            "energy": energy_dict,
            "coverage": coverage_dict,
        }

    def summary(self) -> str:
        """Generates a formatted text summary of the verification result."""
        status_str = "PASS" if self.passed else "FAIL"
        lines = [
            "=" * 65,
            f"  UAV MISSION FEASIBILITY & VALIDATION REPORT: [{status_str}]",
            "=" * 65,
            f"Trajectory Duration : {self.trajectory_duration:.2f} s",
            f"Total Samples Checked: {self.total_samples}",
        ]
        if self.trajectory_bounds:
            xb = self.trajectory_bounds.get("x", [])
            yb = self.trajectory_bounds.get("y", [])
            zb = self.trajectory_bounds.get("z", [])
            if len(xb) == 2 and len(yb) == 2 and len(zb) == 2:
                lines.append(
                    f"Trajectory Envelope  : X=[{xb[0]:.1f}, {xb[1]:.1f}]m, "
                    f"Y=[{yb[0]:.1f}, {yb[1]:.1f}]m, Z=[{zb[0]:.1f}, {zb[1]:.1f}]m"
                )

        lines.extend([
            "",
            "1. SPATIAL CLEARANCE CHECK:",
            f"   - Status                 : {'PASS' if self.clearance.passed else 'FAIL'}",
            f"   - Required Buffer        : {self.clearance.buffer_distance:.2f} m",
            f"   - Min Distance Observed  : {self.clearance.min_distance_overall:.2f} m",
            f"   - Min Terrain Clearance  : {self.clearance.min_terrain_distance:.2f} m",
            f"   - Min Obstacle Clearance : {self.clearance.min_obstacle_distance:.2f} m",
            f"   - Total Clearance Alerts : {len(self.clearance.violations)}",
        ])
        if self.clearance.per_obstacle_min_distances:
            obs_parts = [
                f"{name}: {info['min_distance_m']:.2f}m @ t={info['t']:.1f}s "
                f"pos=({info['position'][0]:.1f}, {info['position'][1]:.1f}, {info['position'][2]:.1f})"
                for name, info in self.clearance.per_obstacle_min_distances.items()
            ]
            lines.append(f"   - Per-Obstacle Closest   : {'; '.join(obs_parts)}")

        if self.geofence is not None:
            lines.extend([
                "",
                "2. GEOFENCE ADHERENCE CHECK:",
                f"   - Status                 : {'PASS' if self.geofence.passed else 'FAIL'}",
                f"   - Min Boundary Margin    : {self.geofence.min_boundary_margin:.2f} m",
                f"   - Geofence Breaches      : {len(self.geofence.violations)}",
            ])
            if self.geofence.worst_breach is not None:
                wb = self.geofence.worst_breach
                pos = wb["position"]
                axes = ", ".join(wb.get("breached_axes") or []) or "boundary"
                lines.append(
                    f"   - Worst Geofence Breach  : t={wb['t']:.2f}s pos=({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}) "
                    f"margin={wb['margin_m']:.2f}m ({axes})"
                )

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
            if self.coverage_telemetry:
                swath = self.coverage_telemetry.get("sensor_swath_width_m")
                mean_agl = self.coverage_telemetry.get("mean_agl_m")
                if isinstance(swath, dict) and mean_agl is not None:
                    lines.append(
                        f"   - Effective Sensor Swath     : {swath['mean']:.1f} m "
                        f"(min={swath['min']:.1f}m, max={swath['max']:.1f}m @ mean AGL={mean_agl:.1f}m)"
                    )
                ub = self.coverage_telemetry.get("uncovered_bounds_m")
                if ub:
                    lines.append(
                        f"   - Uncovered Region Bounds    : X=[{ub[0]:.1f}, {ub[2]:.1f}]m, Y=[{ub[1]:.1f}, {ub[3]:.1f}]m"
                    )
                nfz_ov = self.coverage_telemetry.get("search_area_nfz_overlap_m2")
                if nfz_ov is not None and nfz_ov > 0:
                    lines.append(f"   - Search-NFZ Overlap Area    : {nfz_ov:,.1f} m²")

        if not self.passed:
            lines.append("")
            lines.append("PER-DOMAIN VIOLATION HIGHLIGHTS:")
            highlights: List[str] = []

            # Spatial clearance: worst violation per obstacle/terrain
            if self.clearance.violations:
                worst_by_obs: Dict[str, Violation] = {}
                for v in self.clearance.violations:
                    prev = worst_by_obs.get(v.obstacle_name)
                    if prev is None or v.actual_distance < prev.actual_distance:
                        worst_by_obs[v.obstacle_name] = v
                for obs_name, v in worst_by_obs.items():
                    cnt = sum(1 for item in self.clearance.violations if item.obstacle_name == obs_name)
                    highlights.append(
                        f"   [Clearance - {obs_name} x{cnt}] worst @ t={v.t:.2f}s "
                        f"pos=({v.position[0]:.1f}, {v.position[1]:.1f}, {v.position[2]:.1f}): "
                        f"{v.description} (dist={v.actual_distance:.2f}, req={v.required_distance:.2f})"
                    )

            # Geofence: first and worst breach
            if self.geofence and self.geofence.violations:
                v_first = self.geofence.violations[0]
                v_worst = min(self.geofence.violations, key=lambda item: item.actual_distance)
                highlights.append(
                    f"   [Geofence x{len(self.geofence.violations)}] first @ t={v_first.t:.2f}s "
                    f"pos=({v_first.position[0]:.1f}, {v_first.position[1]:.1f}, {v_first.position[2]:.1f}) "
                    f"margin={v_first.actual_distance:.2f}m; worst @ t={v_worst.t:.2f}s "
                    f"pos=({v_worst.position[0]:.1f}, {v_worst.position[1]:.1f}, {v_worst.position[2]:.1f}) "
                    f"margin={v_worst.actual_distance:.2f}m"
                )

            # Energy
            if self.energy and self.energy.violations:
                for v in self.energy.violations[:2]:
                    highlights.append(
                        f"   [Energy] t={v.t:.2f}s: {v.description} "
                        f"(val={v.actual_distance:.2f}, req={v.required_distance:.2f})"
                    )

            # Coverage
            for v in self.coverage_violations:
                highlights.append(
                    f"   [Coverage] {v.description} "
                    f"(achieved={v.actual_distance:.1f} m², req={v.required_distance:.1f} m²)"
                )

            lines.extend(highlights)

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
        min_terrain_loc: Optional[Dict[str, Any]] = None
        min_obstacle_dist = np.inf
        min_geofence_margin = np.inf
        worst_geofence_breach: Optional[Dict[str, Any]] = None

        per_obstacle_min: Dict[str, Dict[str, Any]] = {}
        min_x = min_y = min_z = np.inf
        max_x = max_y = max_z = -np.inf

        agls: List[float] = []
        swath_widths: List[float] = []
        half_fov_tan = float(np.tan(self.sensor.half_fov_radians)) if self.sensor is not None else 0.0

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

        gf_bounds = self.geofence.boundary_polygon.bounds if self.geofence is not None else None

        for i, sample in enumerate(samples):
            p = sample.position
            t = sample.t
            times.append(t)

            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            if px < min_x:
                min_x = px
            if px > max_x:
                max_x = px
            if py < min_y:
                min_y = py
            if py > max_y:
                max_y = py
            if pz < min_z:
                min_z = pz
            if pz > max_z:
                max_z = pz

            if self.sensor is not None:
                ground_z = self.terrain.get_elevation(px, py) if self.terrain is not None else 0.0
                agl = max(0.0, pz - float(ground_z))
                agls.append(agl)
                swath_widths.append(2.0 * agl * half_fov_tan)

            # --- Terrain Clearance Check ---
            curr_terrain_dist = np.inf
            if self.terrain is not None:
                curr_terrain_dist = self.terrain.distance_to_point(p)
                if curr_terrain_dist < min_terrain_dist:
                    min_terrain_dist = curr_terrain_dist
                    min_terrain_loc = {
                        "min_distance_m": round(float(curr_terrain_dist), 2),
                        "t": round(float(t), 2),
                        "position": [round(px, 2), round(py, 2), round(pz, 2)],
                    }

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

                prev_obs = per_obstacle_min.get(obs.name)
                if prev_obs is None or d_obs < prev_obs["min_distance_m"]:
                    per_obstacle_min[obs.name] = {
                        "min_distance_m": round(float(d_obs), 2),
                        "t": round(float(t), 2),
                        "position": [round(px, 2), round(py, 2), round(pz, 2)],
                    }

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
                    if worst_geofence_breach is None or margin < worst_geofence_breach["margin_m"]:
                        breached_axes: List[str] = []
                        if gf_bounds is not None:
                            gx_min, gy_min, gx_max, gy_max = gf_bounds
                            if px < gx_min:
                                breached_axes.append(f"X={px:.1f} < {gx_min:g}")
                            elif px > gx_max:
                                breached_axes.append(f"X={px:.1f} > {gx_max:g}")
                            if py < gy_min:
                                breached_axes.append(f"Y={py:.1f} < {gy_min:g}")
                            elif py > gy_max:
                                breached_axes.append(f"Y={py:.1f} > {gy_max:g}")
                        if pz < self.geofence.min_altitude:
                            breached_axes.append(f"Z={pz:.1f} < {self.geofence.min_altitude:g}")
                        elif pz > self.geofence.max_altitude:
                            breached_axes.append(f"Z={pz:.1f} > {self.geofence.max_altitude:g}")
                        worst_geofence_breach = {
                            "t": round(float(t), 2),
                            "position": [round(px, 2), round(py, 2), round(pz, 2)],
                            "margin_m": round(float(margin), 2),
                            "breached_axes": breached_axes,
                        }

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
        coverage_telemetry: Dict[str, Any] = {}
        if self.sensor is not None:
            cov_sim = SensorCoverageSimulator(
                sensor=self.sensor,
                search_area=self.search_area,
                terrain=self.terrain
            )
            coverage_res = cov_sim.simulate_coverage(trajectory)

            if swath_widths:
                coverage_telemetry["mean_agl_m"] = round(float(np.mean(agls)), 2)
                coverage_telemetry["sensor_swath_width_m"] = {
                    "min": round(float(np.min(swath_widths)), 2),
                    "mean": round(float(np.mean(swath_widths)), 2),
                    "max": round(float(np.max(swath_widths)), 2),
                }
            if coverage_res.uncovered_polygon is not None and not coverage_res.uncovered_polygon.is_empty:
                coverage_telemetry["uncovered_bounds_m"] = [
                    round(float(val), 2) for val in coverage_res.uncovered_polygon.bounds
                ]
            if self.search_area is not None and self.obstacles:
                nfz_overlap = 0.0
                for obs in self.obstacles:
                    if "NFZ" in obs.name and hasattr(obs, "polygon"):
                        inter = self.search_area.boundary_polygon.intersection(obs.polygon)
                        nfz_overlap += float(inter.area)
                if nfz_overlap > 0.0:
                    coverage_telemetry["search_area_nfz_overlap_m2"] = round(nfz_overlap, 2)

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
            },
            per_obstacle_min_distances=per_obstacle_min,
            min_terrain_location=min_terrain_loc,
        )

        geofence_res = None
        if self.geofence is not None:
            geofence_passed = (len(geofence_violations) == 0)
            geofence_res = GeofenceCheckResult(
                passed=geofence_passed,
                min_boundary_margin=float(min_geofence_margin),
                violations=geofence_violations,
                worst_breach=worst_geofence_breach,
            )

        trajectory_bounds = None
        if samples:
            trajectory_bounds = {
                "x": [round(min_x, 2), round(max_x, 2)],
                "y": [round(min_y, 2), round(max_y, 2)],
                "z": [round(min_z, 2), round(max_z, 2)],
            }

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
            trajectory_bounds=trajectory_bounds,
            coverage_telemetry=coverage_telemetry,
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
