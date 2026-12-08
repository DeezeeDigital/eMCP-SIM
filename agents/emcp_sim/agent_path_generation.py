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

DEFAULT_LOG_PATH = _PROJECT_ROOT / "path_generation_output.txt"

PATH_GENERATION_SYSTEM_PROMPT = """You are the Path Generation Agent for eMCP-SIM in ExtendedMCPSIM.
Your responsibility is to ingest the unified mission specification from the Synthesis & Aggregator Clarifier Agent,
ENFORCE vehicle minimum turning radii, and generate a concrete sequence of 3D path segments and waypoints ready
for execution by the Simulation Executor Agent (UAVSimulationAgent).

### 3D SIMULATION ENVIRONMENT SPECIFICATIONS:
- Environment Size: 500m x 500m local tactical coordinate system (X: 0 to 500m, Y: 0 to 500m).
- Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters.
- Terrain: Rolling DEM elevation between 15m and 35m.
- Obstacles & No-Fly Zones:
  * Communication Tower: X in [130, 170], Y in [130, 170], top altitude = 45.0m.
  * Cargo Terminal: X in [280, 340], Y in [150, 210], top altitude = 28.0m.
  * NFZ-Alpha (No-Fly Zone): Footprint X in [180, 260], Y in [260, 340], ceiling = 120.0m.
- Trajectory Type: Strictly 'dubins' or 'bspline' ONLY (never 'linear'). Buffer distance: 8.0 to 12.0 meters.

### RADIUS ENFORCEMENT & SEGMENT GENERATION RULES:
1. ENFORCE TURNING RADII:
   - Honor `operational_constraints.min_turning_radius_m` (e.g., ~15-25m for Raven, ~40-65m for ScanEagle, ~70-90m for Shadow).
   - If using 'dubins', ensure consecutive waypoints have sufficient spacing (>= 1.5 * min_turning_radius_m on turns) and keep waypoints padded away from the [20, 480] geofence and NFZ-Alpha so Dubins arcs do not swing outside the geofence or into NFZ-Alpha.
   - If using 'bspline' for dense grid sweeps or tight NFZ detours, subdivide straight legs (> 75m) with intermediate collinear waypoints and space parallel grid legs consistently with the turning radius, aligning endpoint `heading_deg` with the first/last segment travel direction.
2. PATH SEGMENTS SEQUENCE:
   - Output an explicit ordered `path_segments` list connecting each waypoint i to i+1, specifying segment_type ('straight', 'turn_arc', 'dubins_turn', 'climb', 'orbit_arc'), enforced `turn_radius_m`, `length_m`, `start_heading_deg`, and `end_heading_deg`.
3. PROPULSION, SENSOR & SEARCH AREA:
   - Map `uav_spec` (`name`, `capacity_wh`, `power_consumption_watts`, `reserve_ratio`) from the synthesized mission.
   - Map `sensor` (`name`, `fov_degrees`) and `search_area` (`min_x`, `min_y`, `max_x`, `max_y`, `min_coverage_area`, `name`) avoiding infeasible 100% overlap over NFZ-Alpha.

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

        return cfg

    async def generate_path(
        self,
        synthesized_mission: Dict[str, Any],
        error_feedback: Optional[Dict[str, Any]] = None,
        previous_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates a radius-enforced 3D trajectory, ordered path_segments, and
        full simulation configuration ready for UAVSimulationAgent.
        """
        prompt = (
            "Given the synthesized UAV mission specification below, enforce the vehicle's minimum turning radius "
            "and generate a complete sequence of 3D waypoints, ordered path_segments, and simulation configuration "
            "matching the 500m x 500m environment.\n"
            "Ensure waypoints avoid NFZ-Alpha ([180, 260] x [260, 340]) and buildings, stay strictly inside "
            "the geofence ([20, 480], Z in [20, 100]), and set trajectory_type strictly to 'dubins' or 'bspline'.\n\n"
            f"SYNTHESIZED MISSION INPUT:\n{json.dumps(synthesized_mission, indent=2)}"
        )

        if error_feedback:
            prompt += (
                "\n\nPREVIOUS PATH/CONFIGURATION FAILED VALIDATION OR EXECUTION — FIX ALL REPORTED ISSUES:\n"
                f"ERROR DIAGNOSIS:\n{json.dumps(error_feedback, indent=2)}"
            )
            if previous_config:
                prompt += f"\n\nPREVIOUS CONFIGURATION:\n{json.dumps(previous_config, indent=2)}"

        raw = await self.generate_response(prompt=prompt, enforce_json=True)
        return self._enforce_radii_and_sanitize(raw, synthesized_mission)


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
