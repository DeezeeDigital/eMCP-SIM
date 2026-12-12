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

try:
    from uav_sim.demo import get_environment_constraints
except ImportError:
    get_environment_constraints = None

DEFAULT_LOG_PATH = _PROJECT_ROOT / "airspace_clarifier_output.txt"

AIRSPACE_CLARIFIER_SYSTEM_PROMPT = """You are the Airspace Clarifier Agent for eMCP-SIM in ExtendedMCPSIM.
Your responsibility is to analyze the user's mission input and environmental context to determine:
1. No-Fly Zones (NFZs), Temporary Flight Restrictions (TFRs), Prohibited Airspace, and physical obstacles.
2. Wind speed, gusts, wind direction, turbulence/wind shear, and weather/terrain environmental impacts.
3. Safe operational geofence boundaries and altitude bands inside the 500m x 500m 3D simulation arena.

### 3D SIMULATION ENVIRONMENT LIMITS & PHYSICS (GROUND TRUTH):
- Arena Size: 500m x 500m local Cartesian coordinate system (X: [0, 500], Y: [0, 500]; +X = East, +Y = North).
- Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters.
- Terrain Elevation: Rolling DEM between ~15m and ~35m (mean ~20.4m).
- Known Obstacles & No-Fly Zones:
  * Communication Tower: X in [130, 170], Y in [130, 170], top = 45.0m.
  * Cargo Terminal: X in [280, 340], Y in [150, 210], top = 28.0m.
  * NFZ-Alpha (Sensitive Facility): X in [180, 260], Y in [260, 340], altitude [0.0, 120.0]m (area = 6,400 m^2).
- Rules:
  * Always honor `environment_constraints` if provided in context.
  * Ensure recommended altitudes stay within geofence Z in [20.0, 100.0]m and clear terrain/obstacle tops by the required buffer.
  * Map/scale any prompt-mentioned NFZs, TFRs, or prohibited zones onto NFZ-Alpha or additional exclusion corridors within the 500m x 500m geofence.

Respond with strict JSON matching this schema:
{
  "geofence_bounds": {
    "x_bounds_m": [20.0, 480.0],
    "y_bounds_m": [20.0, 480.0],
    "min_altitude_m": 20.0,
    "max_altitude_m": 100.0
  },
  "no_fly_zones": [
    {
      "name": "NFZ-Alpha (Sensitive Facility)",
      "x_bounds_m": [180.0, 260.0],
      "y_bounds_m": [260.0, 340.0],
      "min_altitude_m": 0.0,
      "max_altitude_m": 120.0,
      "notes": "string"
    }
  ],
  "obstacles": [
    {
      "name": "Communication Tower",
      "x_bounds_m": [130.0, 170.0],
      "y_bounds_m": [130.0, 170.0],
      "top_altitude_m": 45.0
    },
    {
      "name": "Cargo Terminal",
      "x_bounds_m": [280.0, 340.0],
      "y_bounds_m": [150.0, 210.0],
      "top_altitude_m": 28.0
    }
  ],
  "wind_conditions": {
    "estimated_wind_knots": float,
    "gusts_knots": float,
    "wind_direction": "string",
    "turbulence_or_shear": "string"
  },
  "environmental_impacts": [
    "string (Terrain, thermal updrafts, sea spray, canopy, or visibility impacts)"
  ],
  "recommended_altitude_band_m": {
    "min_m": float,
    "max_m": float,
    "recommended_cruise_m": float
  },
  "recommended_standoff_distance_m": float,
  "airspace_notes": "string (Summary of airspace restrictions, wind impacts, and routing advisories)"
}
"""


class AirspaceClarifierAgent(BaseAgent):
    """
    eMCP-SIM Airspace Clarifier Agent.
    Determines No-Fly Zones, wind conditions, terrain/obstacle clearances,
    and other environmental impacts from user input and environment constraints.
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Airspace Clarifier Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or AIRSPACE_CLARIFIER_SYSTEM_PROMPT,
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

    async def clarify_airspace(
        self,
        layman_input: str,
        environmental_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Determines NFZs, wind, obstacles, and environmental impacts for the mission."""
        merged_env = dict(environmental_context or {})
        if "environment_constraints" not in merged_env and get_environment_constraints is not None:
            try:
                merged_env["environment_constraints"] = get_environment_constraints()
            except Exception:
                pass

        payload = {
            "user_mission_input": layman_input,
            "environmental_context": merged_env,
        }
        prompt = (
            "Analyze the user mission input and environmental context below.\n"
            "Determine all No-Fly Zones, obstacle clearances, wind conditions, and environmental impacts "
            "within the 500m x 500m 3D simulation arena.\n\n"
            f"AIRSPACE CONTEXT:\n{json.dumps(payload, indent=2)}"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)


async def _main():
    agent = AirspaceClarifierAgent(log_file=None)
    res = await agent.clarify_airspace(
        "Perform Search and Rescue within a 5mi radius avoiding NFZ-Alpha under 20 kt winds."
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
