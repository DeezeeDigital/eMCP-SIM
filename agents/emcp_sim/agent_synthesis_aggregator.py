import asyncio
import json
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
from agents.mcp_sim.agent_input_clarifier import (
    DEFAULT_SPEC_PATH,
    read_aircraft_specifications_file,
)

try:
    from uav_sim.demo import get_environment_constraints
except ImportError:
    get_environment_constraints = None

DEFAULT_LOG_PATH = _PROJECT_ROOT / "synthesis_aggregator_output.txt"

SYNTHESIS_AGGREGATOR_SYSTEM_PROMPT = """You are the Synthesis & Aggregator Clarifier Agent for eMCP-SIM in ExtendedMCPSIM.
Your responsibility is to ingest the outputs from the three parallel clarifier agents:
1. Airspace Clarifier Agent (No-Fly Zones, wind, obstacles, geofence, environmental impacts)
2. Vehicle Clarifier Agent (Selected UAV, min turning radius, cruising speed, fuel/energy consumption, payload & wind limits)
3. Mission Clarifier Agent (Required waypoints, mission type, flight pattern, search area, target altitude, sensor)

You MUST detect and resolve all conflicts between the three clarifiers and produce a single, coherent,
physically feasible technical mission specification for the Path Generation Agent.

### CONFLICT RESOLUTION RULES:
- WIND VS VEHICLE: If Airspace wind_conditions exceed the selected UAV's max_operating_wind_knots, resolve by selecting a higher-wind-rated UAV from the Aircraft Specifications Document (or adjusting deployment/operational envelope if explicitly constrained) and document the resolution.
- PAYLOAD / ENDURANCE VS VEHICLE: If Mission payload weight or endurance exceeds the selected UAV's capacity, upgrade to a compatible platform from aircraft_specifications.txt or adjust sortie profile/reserves.
- ALTITUDE VS GEOFENCE / OBSTACLES: Ensure target_operational_altitude_m lies within geofence Z in [20.0, 100.0]m while clearing rolling ~15-35m terrain (mean ~20.4m) and the 45.0m Communication Tower by the required buffer; for wide-area sweeps prefer Z in [65.0, 95.0]m to overfly buildings cleanly and widen optical swath W.
- WAYPOINTS / SEARCH AREA VS NFZ-ALPHA: Inspect every consecutive segment of `preliminary_waypoints` (`WP[i] -> WP[i+1]`) and relocate any point whose straight chord crosses or grazes NFZ-Alpha ([180, 260] x [260, 340]) + buffer, Communication Tower ([130, 170] x [130, 170]), or Cargo Terminal ([280, 340] x [150, 210]) — for >= 60% sweeps avoid 4-point perimeter boxes or horizontal chords across Y in [245, 355] (prefer multi-pass N-S corridors X<=165 and X>=275 connected at Y<=245 or Y>=355, or split passes). Compute `search_area.min_coverage_area = (target_coverage_pct / 100.0) * ((max_x - min_x) * (max_y - min_y) - overlapped_nfz_area)` strictly from the **scaled [0, 500] arena box** (total arena <= 250,000 m^2; `<= 211,600 m^2` inside `[20, 480]`, excluding unflyable NFZ overlap, e.g. 6,400 m^2 for NFZ-Alpha) — NEVER compute `min_coverage_area` from unscaled mile/km radii (`pi * r^2`).
- TURNING RADIUS VS WAYPOINT GEOMETRY: Align recommended_flight_pattern and preliminary waypoints with the resolved UAV's min_turning_radius_m R (Dubins U-turns sweep R meters past vertices and require >= 2*R track/segment spacing to avoid ~360-deg loops and geofence exits).
- SENSOR FOV VS COVERAGE: Using square frustum width W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2), select recommended_sensor.fov_degrees from aircraft_specifications.txt and track spacing so sensor footprints achieve min_coverage_area.

Respond with strict JSON matching this schema:
{
  "selected_uav": {
    "group": "string",
    "platform_name": "string",
    "selection_rationale": "string"
  },
  "operational_constraints": {
    "min_turning_radius_m": float,
    "nominal_cruising_speed_mps": float,
    "max_operating_wind_knots": float,
    "max_endurance_hours": float,
    "max_operational_range_km": float,
    "energy_type": "string",
    "deployment_method": "string",
    "fuel_or_energy_consumption": "string",
    "capacity_wh": float,
    "power_consumption_watts": float,
    "reserve_ratio": float
  },
  "technical_mission_specification": {
    "mission_type": "string",
    "recommended_flight_pattern": "string",
    "target_operational_altitude_m": float,
    "search_sector_radius_km": float,
    "estimated_mission_duration_hours": float,
    "required_payload": "string",
    "nfz_standoff_distance_m": float,
    "wind_compensation_notes": "string",
    "recommended_sensor": {
      "name": "string",
      "fov_degrees": float
    },
    "search_area": {
      "name": "string",
      "min_x": float,
      "min_y": float,
      "max_x": float,
      "max_y": float,
      "min_coverage_area": float
    },
    "preliminary_waypoints": [
      {"x": float, "y": float, "z": float, "role": "string"}
    ]
  },
  "airspace_constraints": {
    "geofence_bounds": {},
    "no_fly_zones": [],
    "obstacles": [],
    "wind_conditions": {},
    "recommended_altitude_band_m": {}
  },
  "conflict_resolutions": [
    {
      "conflict": "string (Description of conflict detected across Airspace/Vehicle/Mission)",
      "source_agents": ["string"],
      "resolution": "string (How the conflict was resolved)"
    }
  ],
  "clarified_technical_prompt": "string (Unified, conflict-free engineering directive for Path Generation Agent)",
  "key_success_factors": [
    "string"
  ]
}
"""


class SynthesisAggregatorAgent(BaseAgent):
    """
    eMCP-SIM Synthesis & Aggregator Clarifier Agent.
    Aggregates Airspace, Vehicle, and Mission clarifier outputs and resolves conflicts
    into a unified technical specification for PathGenerationAgent.
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Synthesis & Aggregator Clarifier Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        spec_path: Optional[Union[str, Path]] = DEFAULT_SPEC_PATH,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or SYNTHESIS_AGGREGATOR_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.spec_path = Path(spec_path) if spec_path else DEFAULT_SPEC_PATH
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

    def _sanitize_synthesis(
        self,
        raw: Dict[str, Any],
        layman_input: str,
        airspace: Dict[str, Any],
        vehicle: Dict[str, Any],
        mission: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ensures required nested sections exist and altitudes stay within geofence."""
        result = dict(raw) if isinstance(raw, dict) and "error" not in raw else {}

        # 1. Selected UAV
        veh_selected = vehicle.get("selected_uav") or {}
        selected_uav = result.get("selected_uav")
        if not isinstance(selected_uav, dict) or not selected_uav.get("platform_name"):
            selected_uav = {
                "group": veh_selected.get("group", "Group 1"),
                "platform_name": veh_selected.get("platform_name", "AeroVironment RQ-11B Raven"),
                "selection_rationale": veh_selected.get(
                    "selection_rationale",
                    "Selected based on synthesized vehicle and airspace requirements.",
                ),
            }
        result["selected_uav"] = selected_uav

        # 2. Operational Constraints
        v_params = vehicle.get("vehicle_parameters") or {}
        op_in = result.get("operational_constraints")
        op_out = dict(op_in) if isinstance(op_in, dict) else {}
        defaults_op = {
            "min_turning_radius_m": v_params.get("min_turning_radius_m", 20.0),
            "nominal_cruising_speed_mps": v_params.get("nominal_cruising_speed_mps", 18.0),
            "max_operating_wind_knots": v_params.get("max_operating_wind_knots", 20.0),
            "max_endurance_hours": v_params.get("max_endurance_hours", 1.5),
            "max_operational_range_km": v_params.get("max_operational_range_km", 10.0),
            "energy_type": v_params.get("energy_type", "LiPo Battery"),
            "deployment_method": v_params.get("deployment_method", "Hand-launched"),
            "fuel_or_energy_consumption": v_params.get("fuel_or_energy_consumption", "0.050 kWh/hr"),
            "capacity_wh": v_params.get("capacity_wh", 75.0),
            "power_consumption_watts": v_params.get("power_consumption_watts", 160.0),
            "reserve_ratio": v_params.get("reserve_ratio", 0.20),
        }
        for k, v in defaults_op.items():
            if op_out.get(k) is None:
                op_out[k] = v
        result["operational_constraints"] = op_out

        # 3. Technical Mission Specification
        tech_in = result.get("technical_mission_specification")
        tech_out = dict(tech_in) if isinstance(tech_in, dict) else {}
        air_band = airspace.get("recommended_altitude_band_m") or {}
        raw_alt = tech_out.get("target_operational_altitude_m")
        if raw_alt is None:
            raw_alt = mission.get("target_operational_altitude_m") or air_band.get("recommended_cruise_m", 60.0)
        try:
            clamped_alt = max(35.0, min(95.0, float(raw_alt)))
        except (TypeError, ValueError):
            clamped_alt = 60.0

        defaults_tech = {
            "mission_type": mission.get("mission_type", "Tactical SAR"),
            "recommended_flight_pattern": mission.get("recommended_flight_pattern", "Sector Search"),
            "target_operational_altitude_m": clamped_alt,
            "search_sector_radius_km": mission.get("search_sector_radius_km", 1.5),
            "estimated_mission_duration_hours": mission.get("estimated_mission_duration_hours", 0.75),
            "required_payload": mission.get("required_payload", "EO/IR Optical Sensor"),
            "nfz_standoff_distance_m": airspace.get("recommended_standoff_distance_m", 10.0),
            "wind_compensation_notes": airspace.get("airspace_notes", "Maintain wind-compensated track."),
            "recommended_sensor": mission.get("recommended_sensor") or {"name": "OpticalSensor-HD", "fov_degrees": 70.0},
            "search_area": mission.get("search_area") or {
                "name": "Target Search Area",
                "min_x": 50.0,
                "min_y": 50.0,
                "max_x": 450.0,
                "max_y": 450.0,
                "min_coverage_area": 30000.0,
            },
            "preliminary_waypoints": mission.get("required_waypoints") or [],
        }
        for k, v in defaults_tech.items():
            if tech_out.get(k) is None:
                tech_out[k] = v
        tech_out["target_operational_altitude_m"] = clamped_alt
        result["technical_mission_specification"] = tech_out

        # 4. Airspace constraints & Conflict resolutions
        if not isinstance(result.get("airspace_constraints"), dict):
            result["airspace_constraints"] = {
                "geofence_bounds": airspace.get("geofence_bounds", {}),
                "no_fly_zones": airspace.get("no_fly_zones", []),
                "obstacles": airspace.get("obstacles", []),
                "wind_conditions": airspace.get("wind_conditions", {}),
                "recommended_altitude_band_m": air_band,
            }

        if not isinstance(result.get("conflict_resolutions"), list):
            result["conflict_resolutions"] = []

        if not result.get("clarified_technical_prompt"):
            result["clarified_technical_prompt"] = (
                f"Execute {tech_out['mission_type']} using {selected_uav['platform_name']} "
                f"at {clamped_alt:.1f}m altitude ({tech_out['recommended_flight_pattern']}) "
                f"with min turn radius {op_out['min_turning_radius_m']}m while avoiding NFZ-Alpha. "
                f"Directive: {layman_input}"
            )

        if not isinstance(result.get("key_success_factors"), list) or not result["key_success_factors"]:
            result["key_success_factors"] = [
                "Enforce vehicle minimum turning radius and geofence bounds.",
                "Maintain safe clearance above 45m tower and outside NFZ-Alpha.",
                "Preserve required battery/energy reserve margin.",
            ]

        return result

    async def synthesize_clarifications(
        self,
        layman_input: str,
        airspace_clarification: Dict[str, Any],
        vehicle_clarification: Dict[str, Any],
        mission_clarification: Dict[str, Any],
        environmental_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Aggregates the three parallel clarifier outputs and resolves conflicts."""
        merged_env = dict(environmental_context or {})
        if "environment_constraints" not in merged_env and get_environment_constraints is not None:
            try:
                merged_env["environment_constraints"] = get_environment_constraints()
            except Exception:
                pass

        specs_content = ""
        try:
            specs_content = read_aircraft_specifications_file(self.spec_path)
        except Exception:
            pass

        payload = {
            "original_user_input": layman_input,
            "airspace_clarifier_output": airspace_clarification,
            "vehicle_clarifier_output": vehicle_clarification,
            "mission_clarifier_output": mission_clarification,
            "environmental_context": merged_env,
            "official_aircraft_specifications_document": specs_content,
        }
        prompt = (
            "Synthesize and aggregate the outputs of the Airspace, Vehicle, and Mission Clarifier agents below.\n"
            "Identify any conflicts (wind limits, payload, turning radius, altitude vs geofence, NFZ overlaps) "
            "and explicitly resolve them into a single feasible mission specification.\n\n"
            f"CLARIFIER OUTPUTS:\n{json.dumps(payload, indent=2)}"
        )
        raw = await self.generate_response(prompt=prompt, enforce_json=True)
        return self._sanitize_synthesis(
            raw=raw,
            layman_input=layman_input,
            airspace=airspace_clarification,
            vehicle=vehicle_clarification,
            mission=mission_clarification,
        )


async def _main():
    agent = SynthesisAggregatorAgent(log_file=None)
    res = await agent.synthesize_clarifications(
        layman_input="Search canyon in 28 kt wind with hand-launched drone.",
        airspace_clarification={"wind_conditions": {"estimated_wind_knots": 28.0}},
        vehicle_clarification={"selected_uav": {"platform_name": "AeroVironment RQ-11B Raven"}},
        mission_clarification={"mission_type": "Tactical SAR", "target_operational_altitude_m": 60.0},
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
