import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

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

DEFAULT_LOG_PATH = _PROJECT_ROOT / "vehicle_clarifier_output.txt"

VEHICLE_CLARIFIER_SYSTEM_PROMPT = """You are the Vehicle Clarifier Agent for eMCP-SIM in ExtendedMCPSIM.
Your responsibility is to analyze the user's mission input against the Official Aircraft Specifications Document
and infer detailed vehicle performance parameters, including:
- Optimal UAV platform selection and rejection reasoning for other candidates.
- Minimum Turning Radius (min_turning_radius_m).
- Cruising Speed (nominal_cruising_speed_mps) and stall speed if applicable.
- Fuel / Energy Consumption, usable capacity, power draw, reserve ratio, max wind limit, endurance, range, and deployment method.

### SIMULATION PROPULSION / BATTERY MAPPING REFERENCE:
Map the selected UAV platform from aircraft_specifications.txt into 3D simulation battery/propulsion equivalents:
- Group 1 (AeroVironment RQ-11B Raven): capacity_wh ~ 60.0 to 75.0 Wh, power_consumption_watts ~ 140.0 to 160.0 W, reserve_ratio ~ 0.20, min_turning_radius_m ~ 15.0 to 25.0 m, nominal_cruising_speed_mps ~ 18.0 m/s, nominal_sensor_fov_degrees ~ 70.0 deg.
- Group 2 (Boeing Insitu ScanEagle): capacity_wh ~ 120.0 to 200.0 Wh, power_consumption_watts ~ 160.0 to 180.0 W, reserve_ratio ~ 0.20, min_turning_radius_m ~ 40.0 to 65.0 m, nominal_cruising_speed_mps ~ 28.0 m/s, nominal_sensor_fov_degrees ~ 72.0 deg.
- Group 3 (AAI RQ-7B Shadow): capacity_wh ~ 300.0 to 500.0 Wh, power_consumption_watts ~ 250.0 to 350.0 W, reserve_ratio ~ 0.20, min_turning_radius_m ~ 70.0 to 120.0 m, nominal_cruising_speed_mps ~ 45.0 m/s (stall 28.0 m/s), nominal_sensor_fov_degrees ~ 75.0 deg.

Respond with strict JSON matching this schema:
{
  "selected_uav": {
    "group": "string (Group designation from specifications document)",
    "platform_name": "string (Aircraft name from specifications document)",
    "selection_rationale": "string (Why this vehicle fits and why other candidates do/don't fit)"
  },
  "vehicle_parameters": {
    "min_turning_radius_m": float,
    "nominal_cruising_speed_mps": float,
    "stall_speed_mps": float,
    "fuel_or_energy_consumption": "string (e.g. '0.050 kWh/hr' or '0.850 kg/hr')",
    "capacity_wh": float,
    "power_consumption_watts": float,
    "reserve_ratio": float,
    "max_operating_wind_knots": float,
    "max_endurance_hours": float,
    "max_operational_range_km": float,
    "payload_capacity_lbs": float,
    "nominal_sensor_fov_degrees": float,
    "energy_type": "string",
    "deployment_method": "string"
  },
  "candidate_evaluations": [
    {
      "platform_name": "string",
      "viable": bool,
      "notes": "string"
    }
  ],
  "vehicle_constraints_notes": "string (Key trade-offs, payload penalties, or potential conflicts for Synthesis)"
}
"""


class VehicleClarifierAgent(BaseAgent):
    """
    eMCP-SIM Vehicle Clarifier Agent.
    Infers vehicle parameters such as Minimum Turning Radius, Cruising Speed,
    and Fuel/Energy Consumption from aircraft_specifications.txt.
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Vehicle Clarifier Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        spec_path: Optional[Union[str, Path]] = DEFAULT_SPEC_PATH,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or VEHICLE_CLARIFIER_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.spec_path = Path(spec_path) if spec_path else DEFAULT_SPEC_PATH
        self.log_file = Path(log_file) if log_file else None

    def get_aircraft_specifications(self) -> str:
        """Dynamically reads aircraft_specifications.txt using shared reader."""
        return read_aircraft_specifications_file(self.spec_path)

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

    async def clarify_vehicle(
        self,
        layman_input: str,
        environmental_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Infers vehicle platform, minimum turning radius, cruising speed, and fuel consumption."""
        specs_content = self.get_aircraft_specifications()
        payload = {
            "user_mission_input": layman_input,
            "environmental_context": environmental_context or {},
            "official_aircraft_specifications_document": specs_content,
        }
        prompt = (
            "Analyze the user mission request against the Official Aircraft Specifications Document.\n"
            "Select the optimal UAV platform and infer Minimum Turning Radius, Cruising Speed, "
            "Fuel/Energy Consumption, endurance, wind rating, and deployment constraints.\n\n"
            f"VEHICLE SELECTION CONTEXT:\n{json.dumps(payload, indent=2)}"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)


async def _main():
    agent = VehicleClarifierAgent(log_file=None)
    res = await agent.clarify_vehicle(
        "Perform Search and Rescue in a tight canyon with 10 kt wind, backpack hand-launch."
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
