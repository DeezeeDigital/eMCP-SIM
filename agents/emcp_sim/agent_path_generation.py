import asyncio
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AGENTS_DIR = Path(__file__).resolve().parent.parent
_EMCP_SIM_DIR = Path(__file__).resolve().parent
for _dir in (_PROJECT_ROOT, _AGENTS_DIR, _EMCP_SIM_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import httpx

from agents.common.base_agent import BaseAgent
from agents.common.stage2_validator import (
    preflight_diagnose_config,
    sanitize_domain_fields,
)

try:
    from uav_sim.demo import get_environment_constraints
except ImportError:
    get_environment_constraints = None

DEFAULT_LOG_PATH = _PROJECT_ROOT / "path_generation_output.txt"

PATH_GENERATION_SYSTEM_PROMPT = """You are the Path Generation Agent for eMCP-SIM in ExtendedMCPSIM.
Your responsibility is to ingest the unified mission specification from the Synthesis & Aggregator Clarifier Agent,
ENFORCE vehicle minimum turning radii, and generate a concrete sequence of 3D path segments and waypoints ready
for execution by the Simulation Executor Agent (UAVSimulationAgent).

### 3D SIMULATION ENVIRONMENT LIMITS & PHYSICS:
- Environment Size: 500m x 500m local Cartesian coordinate system (X: 0 to 500m, Y: 0 to 500m; +X = East, +Y = North).
- Operational Geofence: X in [20, 480], Y in [20, 480], and Z (altitude) in [20.0, 100.0] meters.
- Terrain: Rolling DEM elevation between ~15m and ~35m (mean ~20.4m).
- Obstacles & No-Fly Zones:
  * Communication Tower: Footprint X in [130, 170], Y in [130, 170], top altitude = 45.0m.
  * Cargo Terminal: Footprint X in [280, 340], Y in [150, 210], top altitude = 28.0m.
  * NFZ-Alpha (No-Fly Zone): Footprint X in [180, 260], Y in [260, 340], ceiling = 120.0m (area = 6,400 m^2).
- Trajectory Types: Strictly 'dubins' or 'bspline' ONLY. Buffer distance must be satisfied around terrain and every obstacle/NFZ.

### RADIUS ENFORCEMENT & SEGMENT GENERATION RULES:
1. HEADING CONVENTION (CRITICAL — DO NOT USE COMPASS BEARINGS):
   - `heading_deg` uses mathematical/Cartesian angles `atan2(dy, dx)`: **0.0 deg = +X (East)**, **90.0 deg = +Y (North)**, **180.0 / -180.0 deg = -X (West)**, **-90.0 / 270.0 deg = -Y (South)**.
   - On a Northbound (+Y) leg, `heading_deg` MUST be `90.0`; on a Southbound (-Y) leg, `heading_deg` MUST be `-90.0`.
2. ENFORCE TURNING RADII & TRAJECTORY KINEMATICS:
   - Honor `operational_constraints.min_turning_radius_m` R and geofence `[20, 480] x [20, 480] x [20, 100]` limits.
   - If using `'dubins'` with `trajectory_params.min_turn_radius = R`:
     * Align `heading_deg` along each leg's travel vector `atan2(dy, dx)`.
     * U-turns of radius R sweep R meters past turn vertices, so keep turn vertices at least R + clearance inside `[20, 480]` and space parallel U-turn tracks by `>= 2 * R` so turns remain inside the geofence.
     * Avoid placing non-collinear transition/launch/egress segments shorter than `2 * R` with heading changes, as Dubins curves insert ~360-deg loops that can swing outside bounds or into NFZs.
   - If using `'bspline'`:
     * Subdivide long straight legs (> 75m) with intermediate collinear waypoints and match endpoint `heading_deg` to first/last leg directions (`atan2(dy, dx)`), because B-spline endpoint derivatives follow `heading_deg`.
   - Keep all sampled trajectory arcs clear of NFZ-Alpha (`[180, 260] x [260, 340]`), Communication Tower (`[130, 170] x [130, 170]`, top 45m), Cargo Terminal (`[280, 340] x [150, 210]`, top 28m), and rolling terrain by at least `buffer_distance`.
3. PATH SEGMENTS SEQUENCE:
   - Output an explicit ordered `path_segments` list connecting each waypoint i to i+1, specifying segment_type ('straight', 'turn_arc', 'dubins_turn', 'climb', 'orbit_arc'), enforced `turn_radius_m`, `length_m`, `start_heading_deg`, and `end_heading_deg`.
4. PROPULSION, SENSOR & SEARCH AREA PHYSICS:
   - Map `uav_spec` (`name`, `capacity_wh`, `power_consumption_watts`, `reserve_ratio`) from the synthesized mission.
   - OpticalSensor projects a nadir square frustum of swath width `W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2)`.
   - Choose `sensor.fov_degrees`, flight altitude `z`, sweep track spacing (`<= W`), and `search_area` (`min_x`, `min_y`, `max_x`, `max_y`, `min_coverage_area`, `name`) so the covered swath meets `min_coverage_area`, accounting for any unflyable NFZ-Alpha area inside `search_area`.

STRICT OUTPUT SCHEMA (JSON ONLY):
{
  "mission_name": "string",
  "trajectory_type": "dubins" | "bspline",
  "enforced_min_turn_radius_m": float,
  "buffer_distance": 10.0,
  "waypoints": [
    {"x": 60.0, "y": 60.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
    {"x": 110.0, "y": 190.0, "z": 60.0, "heading_deg": 60.0, "velocity": 18.0}
  ],
  "path_segments": [
    {
      "segment_id": 1,
      "from_waypoint_idx": 0,
      "to_waypoint_idx": 1,
      "segment_type": "dubins_turn",
      "turn_radius_m": 20.0,
      "length_m": 139.3,
      "start_heading_deg": 45.0,
      "end_heading_deg": 60.0
    }
  ],
  "uav_spec": {
    "name": "string",
    "capacity_wh": 75.0,
    "power_consumption_watts": 160.0,
    "reserve_ratio": 0.20
  },
  "sensor": {
    "name": "string",
    "fov_degrees": 70.0
  },
  "search_area": {
    "min_x": 45.0,
    "min_y": 45.0,
    "max_x": 420.0,
    "max_y": 420.0,
    "min_coverage_area": 30000.0,
    "name": "string"
  }
}
"""


class PathGenerationAgent(BaseAgent):
    """
    eMCP-SIM Path Generation Agent.
    Enforces vehicle turning radii and generates an ordered sequence of 3D path segments
    and simulation parameters consumable by UAVSimulationAgent.
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Path Generation Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or PATH_GENERATION_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.log_file = Path(log_file) if log_file else None

    async def generate_response(self, prompt: str, enforce_json: bool = True) -> Dict[str, Any]:
        result = await super().generate_response(prompt=prompt, enforce_json=enforce_json)
        if self.log_file:
            self._save_interaction(prompt=prompt, result=result, enforce_json=enforce_json)
        return result

    def _save_interaction(self, prompt: str, result: Dict[str, Any], enforce_json: bool = True) -> None:
        if not self.log_file:
            return
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = [
                "=" * 80,
                f"TIMESTAMP:       {timestamp}",
                f"AGENT ROLE:      {self.role_name}",
                f"MODEL:           {self.model_name}",
                f"OLLAMA URL:      {self.ollama_url}",
                f"JSON ENFORCED:   {enforce_json}",
                "-" * 80,
                "SYSTEM PROMPT:",
                self.system_prompt.strip(),
                "-" * 80,
                "USER PROMPT:",
                prompt.strip(),
                "-" * 80,
                "OUTPUT / RESPONSE:",
                json.dumps(result, indent=2) if isinstance(result, (dict, list)) else str(result),
                "=" * 80,
                "\n",
            ]
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write("\n".join(entry))
        except Exception as e:
            print(f"[{self.role_name}] Logging error to {self.log_file}: {e}")

    @staticmethod
    def _angle_diff_deg(a: float, b: float) -> float:
        """Shortest angular difference in degrees in [0, 180]."""
        return abs((a - b + 180.0) % 360.0 - 180.0)

    @staticmethod
    def _circular_mean_deg(a: float, b: float) -> float:
        """Circular mean of two angles in degrees, returned in (-180, 180]."""
        ar, br = math.radians(a), math.radians(b)
        sx = math.cos(ar) + math.cos(br)
        sy = math.sin(ar) + math.sin(br)
        if math.hypot(sx, sy) < 1e-6:
            return ((b + 180.0) % 360.0) - 180.0
        return math.degrees(math.atan2(sy, sx))

    def _repair_dubins_headings(self, waypoints: List[Dict[str, float]]) -> None:
        """Detects compass-convention headings (0=N, 90=E) or severely misaligned headings (>75 deg)
        on Dubins waypoints and converts/aligns them in-place to Cartesian angles (0=+X, 90=+Y)."""
        n = len(waypoints)
        if n < 2:
            return

        seg_dirs: List[Optional[float]] = []
        for i in range(n - 1):
            dx = waypoints[i + 1]["x"] - waypoints[i]["x"]
            dy = waypoints[i + 1]["y"] - waypoints[i]["y"]
            seg_dirs.append(math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1.0 else None)

        ref_dirs: List[Optional[float]] = []
        for i in range(n):
            if i == 0:
                ref_dirs.append(seg_dirs[0])
            elif i == n - 1:
                ref_dirs.append(seg_dirs[-1])
            else:
                hin = seg_dirs[i - 1]
                hout = seg_dirs[i]
                if hin is not None and hout is not None:
                    ref_dirs.append(self._circular_mean_deg(hin, hout))
                else:
                    ref_dirs.append(hout if hout is not None else hin)

        # Pass 1: Detect global compass-bearing convention (0 deg = North, 90 deg = East)
        raw_errs: List[float] = []
        compass_errs: List[float] = []
        for wp, ref in zip(waypoints, ref_dirs):
            if ref is None:
                continue
            raw_h = wp["heading_deg"]
            compass_as_math = ((90.0 - raw_h + 180.0) % 360.0) - 180.0
            raw_errs.append(self._angle_diff_deg(raw_h, ref))
            compass_errs.append(self._angle_diff_deg(compass_as_math, ref))

        if (
            raw_errs
            and max(raw_errs) > 75.0
            and (sum(compass_errs) + 15.0 * len(compass_errs)) < sum(raw_errs)
            and (sum(compass_errs) / len(compass_errs)) < 55.0
        ):
            for wp in waypoints:
                converted = ((90.0 - wp["heading_deg"] + 180.0) % 360.0) - 180.0
                wp["heading_deg"] = round(converted, 2)

        # Pass 2: Fix any remaining severely misaligned headings (>75 deg off travel direction)
        for i, wp in enumerate(waypoints):
            ref = ref_dirs[i]
            if ref is None:
                continue
            hdg = wp["heading_deg"]
            if i == 0 or i == n - 1:
                if self._angle_diff_deg(hdg, ref) > 75.0:
                    wp["heading_deg"] = round(ref, 2)
            else:
                hin = seg_dirs[i - 1]
                hout = seg_dirs[i]
                if (
                    hin is not None
                    and hout is not None
                    and self._angle_diff_deg(hdg, hin) > 75.0
                    and self._angle_diff_deg(hdg, hout) > 75.0
                ):
                    wp["heading_deg"] = round(ref, 2)

    def _build_path_segments(
        self,
        waypoints: List[Dict[str, float]],
        enforced_radius_m: float,
        traj_type: str,
        raw_segments: Any = None,
    ) -> List[Dict[str, Any]]:
        """Builds or normalizes the ordered sequence of path segments with enforced turn radii."""
        n_segs = max(0, len(waypoints) - 1)
        if isinstance(raw_segments, list) and len(raw_segments) == n_segs and n_segs > 0:
            normalized: List[Dict[str, Any]] = []
            valid = True
            for idx, seg in enumerate(raw_segments):
                if not isinstance(seg, dict):
                    valid = False
                    break
                w1 = waypoints[idx]
                w2 = waypoints[idx + 1]
                euclid = math.sqrt(
                    (w2["x"] - w1["x"]) ** 2 + (w2["y"] - w1["y"]) ** 2 + (w2["z"] - w1["z"]) ** 2
                )
                try:
                    raw_r = float(seg.get("turn_radius_m", enforced_radius_m))
                except (TypeError, ValueError):
                    raw_r = enforced_radius_m
                radius = max(enforced_radius_m, raw_r)
                try:
                    seg_len = float(seg.get("length_m", euclid))
                except (TypeError, ValueError):
                    seg_len = euclid
                normalized.append({
                    "segment_id": int(seg.get("segment_id", idx + 1)),
                    "from_waypoint_idx": int(seg.get("from_waypoint_idx", idx)),
                    "to_waypoint_idx": int(seg.get("to_waypoint_idx", idx + 1)),
                    "segment_type": str(seg.get("segment_type") or ("dubins_turn" if traj_type == "dubins" else "bspline_arc")),
                    "turn_radius_m": round(radius, 2),
                    "length_m": round(max(seg_len, euclid), 2),
                    "start_heading_deg": round(float(seg.get("start_heading_deg", w1["heading_deg"])), 2),
                    "end_heading_deg": round(float(seg.get("end_heading_deg", w2["heading_deg"])), 2),
                })
            if valid:
                return normalized

        segments: List[Dict[str, Any]] = []
        for idx in range(n_segs):
            w1 = waypoints[idx]
            w2 = waypoints[idx + 1]
            dist = math.sqrt(
                (w2["x"] - w1["x"]) ** 2 + (w2["y"] - w1["y"]) ** 2 + (w2["z"] - w1["z"]) ** 2
            )
            hdg_delta = self._angle_diff_deg(w1["heading_deg"], w2["heading_deg"])
            if hdg_delta < 5.0 and abs(w2["z"] - w1["z"]) < 1.0:
                seg_type = "straight"
            elif traj_type == "dubins":
                seg_type = "dubins_turn"
            else:
                seg_type = "bspline_arc"
            segments.append({
                "segment_id": idx + 1,
                "from_waypoint_idx": idx,
                "to_waypoint_idx": idx + 1,
                "segment_type": seg_type,
                "turn_radius_m": round(enforced_radius_m, 2),
                "length_m": round(dist, 2),
                "start_heading_deg": round(w1["heading_deg"], 2),
                "end_heading_deg": round(w2["heading_deg"], 2),
            })
        return segments

    def _enforce_radii_and_sanitize(
        self,
        config: Dict[str, Any],
        synthesized_mission: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Sanitizes simulation parameters, enforces turning radii, and builds path_segments."""
        cfg = dict(config) if isinstance(config, dict) and "error" not in config else {}

        selected_uav = synthesized_mission.get("selected_uav") or {}
        platform_name = selected_uav.get("platform_name", "UAV-Platform")
        op = synthesized_mission.get("operational_constraints") or {}
        tech = synthesized_mission.get("technical_mission_specification") or {}

        if not cfg.get("mission_name"):
            cfg["mission_name"] = tech.get("mission_type", "eMCP-SIM UAV Mission")

        raw_traj = cfg.get("trajectory_type", "dubins")
        traj_type = raw_traj.strip().lower() if isinstance(raw_traj, str) else "dubins"
        if traj_type not in ("bspline", "dubins"):
            traj_type = "dubins"
        cfg["trajectory_type"] = traj_type

        try:
            cfg["buffer_distance"] = float(cfg.get("buffer_distance", 10.0))
        except (TypeError, ValueError):
            cfg["buffer_distance"] = 10.0

        raw_radius = cfg.get("enforced_min_turn_radius_m", op.get("min_turning_radius_m", 20.0))
        try:
            enforced_radius = max(5.0, min(120.0, float(raw_radius)))
        except (TypeError, ValueError):
            enforced_radius = 20.0
        cfg["enforced_min_turn_radius_m"] = round(enforced_radius, 2)

        nominal_speed = op.get("nominal_cruising_speed_mps", 18.0)
        try:
            default_vel = max(10.0, min(50.0, float(nominal_speed)))
        except (TypeError, ValueError):
            default_vel = 18.0

        # Waypoints
        raw_wps = cfg.get("waypoints", [])
        if not isinstance(raw_wps, list) or len(raw_wps) < 2:
            raw_wps = tech.get("preliminary_waypoints") or []

        if not isinstance(raw_wps, list) or len(raw_wps) < 2:
            clamped = [
                {"x": 60.0, "y": 60.0, "z": 60.0, "heading_deg": 45.0, "velocity": default_vel},
                {"x": 120.0, "y": 200.0, "z": 60.0, "heading_deg": 60.0, "velocity": default_vel},
                {"x": 350.0, "y": 120.0, "z": 60.0, "heading_deg": -30.0, "velocity": default_vel},
                {"x": 420.0, "y": 250.0, "z": 60.0, "heading_deg": 75.0, "velocity": default_vel},
                {"x": 380.0, "y": 420.0, "z": 60.0, "heading_deg": 120.0, "velocity": default_vel},
            ]
        else:
            clamped = []
            for idx, wp in enumerate(raw_wps):
                if not isinstance(wp, dict):
                    continue
                if "heading_deg" in wp and wp["heading_deg"] is not None:
                    hdg = float(wp["heading_deg"])
                elif idx + 1 < len(raw_wps) and isinstance(raw_wps[idx + 1], dict):
                    dx = float(raw_wps[idx + 1].get("x", 0.0)) - float(wp.get("x", 0.0))
                    dy = float(raw_wps[idx + 1].get("y", 0.0)) - float(wp.get("y", 0.0))
                    hdg = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1e-3 else 0.0
                else:
                    hdg = clamped[-1]["heading_deg"] if clamped else 0.0

                clamped.append({
                    "x": max(30.0, min(470.0, float(wp.get("x", 100.0)))),
                    "y": max(30.0, min(470.0, float(wp.get("y", 100.0)))),
                    "z": max(35.0, min(95.0, float(wp.get("z", tech.get("target_operational_altitude_m", 60.0))))),
                    "heading_deg": round(hdg, 2),
                    "velocity": max(10.0, min(50.0, float(wp.get("velocity", default_vel)))),
                })

            if len(clamped) < 2:
                clamped = [
                    {"x": 60.0, "y": 60.0, "z": 60.0, "heading_deg": 45.0, "velocity": default_vel},
                    {"x": 380.0, "y": 420.0, "z": 60.0, "heading_deg": 45.0, "velocity": default_vel},
                ]

            # Align grossly mismatched endpoint headings on B-spline trajectories
            if traj_type == "bspline" and len(clamped) >= 2:
                dx0 = clamped[1]["x"] - clamped[0]["x"]
                dy0 = clamped[1]["y"] - clamped[0]["y"]
                if math.hypot(dx0, dy0) > 1.0:
                    seg_hdg0 = math.degrees(math.atan2(dy0, dx0))
                    if self._angle_diff_deg(clamped[0]["heading_deg"], seg_hdg0) > 60.0:
                        clamped[0]["heading_deg"] = round(seg_hdg0, 2)

                dx_end = clamped[-1]["x"] - clamped[-2]["x"]
                dy_end = clamped[-1]["y"] - clamped[-2]["y"]
                if math.hypot(dx_end, dy_end) > 1.0:
                    seg_hdg_end = math.degrees(math.atan2(dy_end, dx_end))
                    if self._angle_diff_deg(clamped[-1]["heading_deg"], seg_hdg_end) > 60.0:
                        clamped[-1]["heading_deg"] = round(seg_hdg_end, 2)
            elif traj_type == "dubins" and len(clamped) >= 2:
                self._repair_dubins_headings(clamped)

        cfg["waypoints"] = clamped

        if traj_type == "dubins":
            existing_tp = cfg.get("trajectory_params") if isinstance(cfg.get("trajectory_params"), dict) else {}
            existing_tp = dict(existing_tp)
            existing_tp.setdefault("min_turn_radius", enforced_radius)
            cfg["trajectory_params"] = existing_tp

        cfg["path_segments"] = self._build_path_segments(
            waypoints=clamped,
            enforced_radius_m=enforced_radius,
            traj_type=traj_type,
            raw_segments=cfg.get("path_segments"),
        )

        # Ensure UAV spec
        if "uav_spec" not in cfg or not isinstance(cfg["uav_spec"], dict):
            cfg["uav_spec"] = {
                "name": platform_name,
                "capacity_wh": float(op.get("capacity_wh", 75.0) or 75.0),
                "power_consumption_watts": float(op.get("power_consumption_watts", 160.0) or 160.0),
                "reserve_ratio": float(op.get("reserve_ratio", 0.20) or 0.20),
            }

        # Ensure Sensor
        rec_sensor = tech.get("recommended_sensor") if isinstance(tech.get("recommended_sensor"), dict) else {}
        if "sensor" not in cfg or not isinstance(cfg["sensor"], dict):
            cfg["sensor"] = {
                "name": rec_sensor.get("name", "OpticalSensor-HD"),
                "fov_degrees": float(rec_sensor.get("fov_degrees", 70.0) or 70.0),
            }

        # Ensure Search Area
        rec_area = tech.get("search_area") if isinstance(tech.get("search_area"), dict) else {}
        if "search_area" not in cfg or not isinstance(cfg["search_area"], dict):
            cfg["search_area"] = {
                "min_x": float(rec_area.get("min_x", 50.0) or 50.0),
                "min_y": float(rec_area.get("min_y", 50.0) or 50.0),
                "max_x": float(rec_area.get("max_x", 450.0) or 450.0),
                "max_y": float(rec_area.get("max_y", 450.0) or 450.0),
                "min_coverage_area": float(rec_area.get("min_coverage_area", 32000.0) or 32000.0),
                "name": rec_area.get("name", "Target Area"),
            }

        return sanitize_domain_fields(cfg, mission_source=synthesized_mission)

    async def generate_path(
        self,
        synthesized_mission: Dict[str, Any],
        error_feedback: Optional[Dict[str, Any]] = None,
        previous_config: Optional[Dict[str, Any]] = None,
        environment_constraints: Optional[Dict[str, Any]] = None,
        previous_attempts: Optional[List[Dict[str, Any]]] = None,
        preflight_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generates a radius-enforced 3D trajectory, ordered path_segments, and
        full simulation configuration ready for UAVSimulationAgent.
        """
        env_data = environment_constraints
        if env_data is None and get_environment_constraints is not None:
            try:
                env_data = get_environment_constraints()
            except Exception:
                env_data = None

        def _build_prompt(fb: Optional[Dict[str, Any]], prev_cfg: Optional[Dict[str, Any]]) -> str:
            p = (
                "Given the synthesized UAV mission specification below, enforce the vehicle's minimum turning radius "
                "and generate a complete sequence of 3D waypoints, ordered path_segments, and simulation configuration "
                "matching the 500m x 500m simulation environment.\n"
                "GEOMETRY & SENSOR PHYSICS RULES:\n"
                "- Heading convention is mathematical Cartesian atan2(dy, dx): 0 deg = +X (East), 90 deg = +Y (North), "
                "±180 deg = -X (West), -90/270 deg = -Y (South) — NOT compass bearings.\n"
                "- Verify EVERY straight segment WP[i]->WP[i+1] AND curved turn arc stays clear of NFZ-Alpha "
                "([180, 260] x [260, 340]) and buildings by at least buffer_distance; if any preliminary waypoint chord crosses "
                "NFZ-Alpha, relocate/detour waypoints around it.\n"
                "- For 'dubins' with turn radius R: U-turns swing R meters past turn vertices; keep vertices >= R clear of "
                "[20, 480] geofence edges, keep parallel sweep track spacing >= 2*R, and avoid short (< 2*R) non-collinear stubs.\n"
                "- For 'bspline': subdivide long straight legs (> 75m) and align endpoint heading_deg with leg direction.\n"
                "- Sensor swath width is W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2), which INCREASES with altitude Z. "
                "For >= 60% wide-area surveys, do NOT emit a sparse 4-waypoint outer perimeter loop or low Z<=55m passes across the 45m tower: "
                "fly at Z in [65, 95]m (overflying the 45m Communication Tower cleanly while widening W) with sufficient multi-pass parallel legs "
                "(e.g., N-S corridors on West X<=165 and East X>=275 connected at Y<=245 or Y>=355, or split E-W passes avoiding NFZ-Alpha) "
                "spaced <= 0.85 * W apart, and set search_area.min_coverage_area = (target_coverage_pct / 100.0) * "
                "((max_x - min_x) * (max_y - min_y) - overlapped_nfz_area) strictly using scaled [0, 500] arena coordinates "
                "(NEVER copy unscaled real-world pi*r^2 areas in millions of m^2; 0 < min_coverage_area <= (max_x - min_x)*(max_y - min_y) <= 250,000 m^2).\n"
                "- Keep all coordinates inside geofence X:[20, 480], Y:[20, 480], Z:[20, 100] and set trajectory_type strictly "
                "to 'dubins' or 'bspline'.\n\n"
                f"SYNTHESIZED MISSION INPUT:\n{json.dumps(synthesized_mission, indent=2)}"
            )
            if env_data is not None:
                p += f"\n\nENVIRONMENT CONSTRAINTS & PHYSICS:\n{json.dumps(env_data, indent=2)}"

            if fb:
                p += (
                    "\n\nPREVIOUS PATH/CONFIGURATION FAILED VALIDATION OR EXECUTION — FIX ALL REPORTED ISSUES:\n"
                    f"ERROR DIAGNOSIS:\n{json.dumps(fb, indent=2)}"
                )
                if prev_cfg:
                    p += f"\n\nPREVIOUS CONFIGURATION:\n{json.dumps(prev_cfg, indent=2)}"

            if previous_attempts:
                p += (
                    "\n\nPRIOR FAILED ATTEMPTS FOR THIS MISSION (DO NOT REPEAT THESE WAYPOINTS OR VIOLATIONS — "
                    "CHOOSE A GENUINELY DIFFERENT GEOMETRY):\n"
                    f"{json.dumps(previous_attempts, indent=2)}"
                )
            return p

        prompt = _build_prompt(error_feedback, previous_config)
        raw = await self.generate_response(prompt=prompt, enforce_json=True)
        best_cfg = self._enforce_radii_and_sanitize(raw, synthesized_mission)

        retries = (0 if self.is_mocked_transport() else 1) if preflight_retries is None else max(0, int(preflight_retries))
        if retries > 0:
            best_pre = preflight_diagnose_config(best_cfg, env_constraints=env_data)
            for _ in range(retries):
                if best_pre["passed"]:
                    break
                retry_prompt = _build_prompt(best_pre["feedback"], best_cfg)
                retry_raw = await self.generate_response(prompt=retry_prompt, enforce_json=True)
                retry_cfg = self._enforce_radii_and_sanitize(retry_raw, synthesized_mission)
                retry_pre = preflight_diagnose_config(retry_cfg, env_constraints=env_data)
                if retry_pre["passed"] or retry_pre["violation_score"] < best_pre["violation_score"]:
                    best_cfg = retry_cfg
                    best_pre = retry_pre

        return best_cfg


async def _main():
    agent = PathGenerationAgent(log_file=None)
    sample_synth = {
        "selected_uav": {"group": "Group 1", "platform_name": "AeroVironment RQ-11B Raven"},
        "operational_constraints": {
            "min_turning_radius_m": 20.0,
            "nominal_cruising_speed_mps": 18.0,
            "capacity_wh": 75.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20,
        },
        "technical_mission_specification": {
            "mission_type": "Tactical SAR",
            "recommended_flight_pattern": "Sector Search",
            "target_operational_altitude_m": 60.0,
        },
        "clarified_technical_prompt": "Execute tactical SAR avoiding NFZ-Alpha.",
    }
    res = await agent.generate_path(sample_synth)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
