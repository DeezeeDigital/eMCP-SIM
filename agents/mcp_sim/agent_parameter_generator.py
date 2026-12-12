import asyncio
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Add project root and agents directory to sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AGENTS_DIR = Path(__file__).resolve().parent.parent
_MCP_SIM_DIR = Path(__file__).resolve().parent
for _dir in (_PROJECT_ROOT, _AGENTS_DIR, _MCP_SIM_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import httpx

try:
    from agents.base_agent import BaseAgent, clean_json_string
except ImportError:
    try:
        from base_agent import BaseAgent, clean_json_string
    except ImportError:
        try:
            from ..base_agent import BaseAgent, clean_json_string
        except ImportError:
            from agents.common.base_agent import BaseAgent, clean_json_string

try:
    from uav_sim.demo import get_environment_constraints
except ImportError:
    get_environment_constraints = None

from agents.common.stage2_validator import (
    preflight_diagnose_config,
    sanitize_domain_fields,
)

DEFAULT_LOG_PATH = _PROJECT_ROOT / "simulation_parameters_output.txt"

PARAMETER_AGENT_SYSTEM_PROMPT = """You are the UAV Simulation Parameter Generator Agent for ExtendedMCPSIM.
Your role is to bridge the high-level mission definition produced by the Input Clarifier Agent and translate it into concrete, quantified simulation parameters ready for immediate execution by the UAV Simulation Agent.

### 3D SIMULATION ENVIRONMENT LIMITS & PHYSICS:
- Environment Size: 500m x 500m local Cartesian coordinate system (X: 0 to 500m, Y: 0 to 500m; +X = East, +Y = North).
- Operational Geofence: X in [20, 480], Y in [20, 480], and Z (altitude) in [20.0, 100.0] meters.
- Terrain: Rolling DEM elevation between ~15m and ~35m (mean ~20.4m).
- Obstacles & No-Fly Zones:
  * Communication Tower: Footprint X in [130, 170], Y in [130, 170], top altitude = 45.0m.
  * Cargo Terminal: Footprint X in [280, 340], Y in [150, 210], top altitude = 28.0m.
  * NFZ-Alpha (No-Fly Zone): Footprint X in [180, 260], Y in [260, 340], ceiling = 120.0m (area = 6,400 m^2).
- Trajectory Types: Strictly 'bspline' or 'dubins' ONLY. Buffer distance must be satisfied around terrain and every obstacle/NFZ.

### TRANSLATION RESPONSIBILITIES:
1. HEADING CONVENTION (CRITICAL — DO NOT USE COMPASS BEARINGS):
   - `heading_deg` uses mathematical/Cartesian angles `atan2(dy, dx)`: **0.0 deg = +X (East)**, **90.0 deg = +Y (North)**, **180.0 / -180.0 deg = -X (West)**, **-90.0 / 270.0 deg = -Y (South)**.
   - On a Northbound (+Y) leg, `heading_deg` MUST be `90.0`; on a Southbound (-Y) leg, `heading_deg` MUST be `-90.0`.
2. WAYPOINT & TRAJECTORY KINEMATICS:
   - Honor `operational_constraints.min_turning_radius_m` R and geofence `[20, 480] x [20, 480] x [20, 100]` limits.
   - If using `'dubins'` with `trajectory_params.min_turn_radius = R`:
     * Align `heading_deg` along each leg's travel vector `atan2(dy, dx)`.
     * U-turns of radius R sweep R meters past turn vertices, so keep turn vertices at least R + clearance inside `[20, 480]` and space parallel U-turn tracks by `>= 2 * R` so turns remain inside the geofence.
     * Avoid placing non-collinear transition/launch/egress segments shorter than `2 * R` with heading changes, as Dubins curves insert ~360-deg loops that can swing outside bounds or into NFZs.
   - If using `'bspline'`:
     * Subdivide long straight legs (> 75m) with intermediate collinear waypoints and match endpoint `heading_deg` to first/last leg directions (`atan2(dy, dx)`), because B-spline endpoint derivatives follow `heading_deg`.
   - Keep all sampled trajectory arcs clear of NFZ-Alpha (`[180, 260] x [260, 340]`), Communication Tower (`[130, 170] x [130, 170]`, top 45m), Cargo Terminal (`[280, 340] x [150, 210]`, top 28m), and rolling terrain by at least `buffer_distance`.
   - Assign `velocity` (m/s) within the chosen UAV's flight envelope (stall speed to cruise/dash speed).
3. UAV PROPULSION / BATTERY MODEL: Map the selected platform into simulation parameters:
   - Group 1 (RQ-11B Raven): capacity_wh ~ 60.0 to 75.0 Wh, power ~ 140.0 to 160.0 Watts, reserve_ratio ~ 0.20.
   - Group 2 (ScanEagle): capacity_wh ~ 120.0 to 200.0 Wh, power ~ 160.0 to 180.0 Watts, reserve_ratio ~ 0.20.
   - Group 3 (RQ-7B Shadow): capacity_wh ~ 300.0 to 500.0 Wh, power ~ 250.0 to 350.0 Watts, reserve_ratio ~ 0.20.
4. SENSOR & SEARCH AREA PHYSICS:
   - OpticalSensor projects a nadir square frustum of swath width `W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2)`.
   - Choose `sensor.fov_degrees`, flight altitude `z`, sweep track spacing (`<= W`), and `search_area` (`min_x`, `min_y`, `max_x`, `max_y`, `min_coverage_area`, `name`) so the covered swath meets `min_coverage_area`, accounting for any unflyable NFZ-Alpha area inside `search_area`.

STRICT OUTPUT SCHEMA (JSON ONLY):
{
  "mission_name": "string",
  "trajectory_type": "bspline" | "dubins",
  "trajectory_params": {"min_turn_radius": float},
  "buffer_distance": 10.0,
  "waypoints": [
    {"x": 50.0, "y": 50.0, "z": 55.0, "heading_deg": 45.0, "velocity": 16.0},
    {"x": 100.0, "y": 180.0, "z": 60.0, "heading_deg": 60.0, "velocity": 16.0},
    {"x": 200.0, "y": 200.0, "z": 65.0, "heading_deg": 15.0, "velocity": 16.0},
    {"x": 350.0, "y": 100.0, "z": 60.0, "heading_deg": -30.0, "velocity": 16.0}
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
    "min_x": 40.0,
    "min_y": 40.0,
    "max_x": 400.0,
    "max_y": 400.0,
    "min_coverage_area": 30000.0,
    "name": "string"
  }
}
"""


class SimulationParameterAgent(BaseAgent):
    """
    Agent that ingests the output from InputClarifierAgent and produces
    quantified, validated parameters consumable by UAVSimulationAgent.
    """

    # Tell pytest not to discover this class as a test suite
    __test__ = False

    def __init__(
        self,
        role_name: str = "Simulation Parameter Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or PARAMETER_AGENT_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.log_file = Path(log_file) if log_file else None

    async def generate_response(self, prompt: str, enforce_json: bool = True) -> Dict[str, Any]:
        """Sends prompt to LLM and records interaction to log file."""
        result = await super().generate_response(prompt=prompt, enforce_json=enforce_json)
        if self.log_file:
            self._save_interaction(prompt=prompt, result=result, enforce_json=enforce_json)
        return result

    def _save_interaction(self, prompt: str, result: Dict[str, Any], enforce_json: bool = True) -> None:
        """Appends interaction history to text log."""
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

    async def generate_simulation_parameters(
        self,
        clarified_mission: Dict[str, Any],
        error_feedback: Optional[Dict[str, Any]] = None,
        previous_config: Optional[Dict[str, Any]] = None,
        environment_constraints: Optional[Dict[str, Any]] = None,
        previous_attempts: Optional[List[Dict[str, Any]]] = None,
        preflight_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Translates clarified mission data into concrete simulation parameters.
        Optionally incorporates diagnostic feedback from ErrorDiagnosisAgent on retries.
        """
        env_data = environment_constraints
        if env_data is None and get_environment_constraints is not None:
            try:
                env_data = get_environment_constraints()
            except Exception:
                env_data = None

        def _build_prompt(fb: Optional[Dict[str, Any]], prev_cfg: Optional[Dict[str, Any]]) -> str:
            p = (
                "Given the clarified UAV mission specification and selected aircraft below,\n"
                "generate concrete, quantified simulation parameters matching the 500m x 500m simulation environment.\n"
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
                "to 'bspline' or 'dubins'.\n\n"
                f"CLARIFIED MISSION INPUT:\n{json.dumps(clarified_mission, indent=2)}"
            )
            if env_data is not None:
                p += f"\n\nENVIRONMENT CONSTRAINTS & PHYSICS:\n{json.dumps(env_data, indent=2)}"

            if fb:
                p += (
                    "\n\nPREVIOUS CONFIGURATION FAILED VALIDATION/EXECUTION — FIX ALL REPORTED ISSUES:\n"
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
        config = await self.generate_response(prompt=prompt, enforce_json=True)
        best_cfg = self._sanitize_config(config, clarified_mission)

        retries = (0 if self.is_mocked_transport() else 1) if preflight_retries is None else max(0, int(preflight_retries))
        if retries > 0:
            best_pre = preflight_diagnose_config(best_cfg, env_constraints=env_data)
            for _ in range(retries):
                if best_pre["passed"]:
                    break
                retry_prompt = _build_prompt(best_pre["feedback"], best_cfg)
                retry_raw = await self.generate_response(prompt=retry_prompt, enforce_json=True)
                retry_cfg = self._sanitize_config(retry_raw, clarified_mission)
                retry_pre = preflight_diagnose_config(retry_cfg, env_constraints=env_data)
                if retry_pre["passed"] or retry_pre["violation_score"] < best_pre["violation_score"]:
                    best_cfg = retry_cfg
                    best_pre = retry_pre

        return best_cfg

    @staticmethod
    def _angle_diff_deg(a: float, b: float) -> float:
        """Shortest angular difference in degrees in [0, 180]."""
        return abs((a - b + 180.0) % 360.0 - 180.0)

    def _sanitize_config(self, config: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
        """Ensures all required simulation keys exist and parameters fall within safe bounds."""
        selected_uav = source.get("selected_uav", {})
        platform_name = selected_uav.get("platform_name", "UAV-Platform")
        specs = source.get("technical_mission_specification", {})

        if "mission_name" not in config:
            config["mission_name"] = specs.get("mission_type", "UAV Mission")

        raw_traj = config.get("trajectory_type", "bspline")
        traj_type = raw_traj.strip().lower() if isinstance(raw_traj, str) else "bspline"
        if traj_type not in ("bspline", "dubins"):
            traj_type = "bspline"
        config["trajectory_type"] = traj_type
        config["buffer_distance"] = float(config.get("buffer_distance", 10.0))

        # Check waypoints
        raw_wps = config.get("waypoints", [])
        if not raw_wps or len(raw_wps) < 2:
            # Generate fallback corridor waypoints avoiding NFZ
            config["waypoints"] = [
                {"x": 60.0, "y": 60.0, "z": 55.0, "heading_deg": 45.0, "velocity": 16.0},
                {"x": 120.0, "y": 200.0, "z": 60.0, "heading_deg": 60.0, "velocity": 16.0},
                {"x": 350.0, "y": 120.0, "z": 60.0, "heading_deg": -30.0, "velocity": 16.0},
                {"x": 420.0, "y": 250.0, "z": 55.0, "heading_deg": 75.0, "velocity": 15.0},
                {"x": 380.0, "y": 420.0, "z": 55.0, "heading_deg": 120.0, "velocity": 15.0},
            ]
        else:
            # Clamp waypoint values within geofence bounds
            clamped = []
            for wp in raw_wps:
                clamped.append({
                    "x": max(30.0, min(470.0, float(wp.get("x", 100.0)))),
                    "y": max(30.0, min(470.0, float(wp.get("y", 100.0)))),
                    "z": max(35.0, min(95.0, float(wp.get("z", 55.0)))),
                    "heading_deg": float(wp.get("heading_deg", 0.0)),
                    "velocity": max(10.0, min(50.0, float(wp.get("velocity", 16.0)))),
                })

            # Align grossly mismatched endpoint headings with adjacent segment direction
            # for B-spline trajectories so endpoint derivative constraints do not cause hooks/overshoot.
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

            config["waypoints"] = clamped

        # Ensure UAV spec
        if "uav_spec" not in config or not isinstance(config["uav_spec"], dict):
            config["uav_spec"] = {
                "name": platform_name,
                "capacity_wh": 75.0,
                "power_consumption_watts": 160.0,
                "reserve_ratio": 0.20,
            }

        # Ensure Sensor
        if "sensor" not in config or not isinstance(config["sensor"], dict):
            config["sensor"] = {
                "name": "OpticalSensor-HD",
                "fov_degrees": 70.0,
            }

        # Ensure Search Area
        if "search_area" not in config or not isinstance(config["search_area"], dict):
            config["search_area"] = {
                "min_x": 50.0,
                "min_y": 50.0,
                "max_x": 450.0,
                "max_y": 450.0,
                "min_coverage_area": 32000.0,
                "name": "Target Area",
            }

        return sanitize_domain_fields(config, mission_source=source)


async def _main():
    print("=" * 80)
    print(" Simulation Parameter Generator Agent Demo")
    print("=" * 80)

    agent = SimulationParameterAgent()
    print(f"Agent Role: {agent.role_name}")
    print(f"Model Name: {agent.model_name}")

    sample_clarified_mission = {
        "selected_uav": {
            "group": "Group 1",
            "platform_name": "AeroVironment RQ-11B Raven",
            "selection_rationale": "High agility for mountain corridor search."
        },
        "operational_constraints": {
            "min_turning_radius_m": 20.0,
            "nominal_cruising_speed_mps": 18.0,
            "max_endurance_hours": 1.5,
            "max_operational_range_km": 10.0
        },
        "technical_mission_specification": {
            "mission_type": "Tactical SAR",
            "recommended_flight_pattern": "Sector Search",
            "target_operational_altitude_m": 55.0,
            "search_sector_radius_km": 1.5
        },
        "clarified_technical_prompt": "Execute tactical search in corridor avoiding NFZ and clearing towers."
    }

    print("\n-> Generating simulation parameters from clarified mission...")
    params = await agent.generate_simulation_parameters(sample_clarified_mission)
    print(f"Generated Parameters:\n{json.dumps(params, indent=2)}")


if __name__ == "__main__":
    asyncio.run(_main())
