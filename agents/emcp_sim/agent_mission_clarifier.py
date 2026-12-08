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

DEFAULT_LOG_PATH = _PROJECT_ROOT / "mission_clarifier_emcp_output.txt"

MISSION_CLARIFIER_SYSTEM_PROMPT = """You are the Mission Clarifier Agent for eMCP-SIM in ExtendedMCPSIM.
Your responsibility is to analyze the user's mission input and infer:
1. Mission type (e.g., 'Tactical SAR', 'Persistent ISR Loiter', 'Wide-Area Radar Grid Sweep', 'Comms Relay').
2. Recommended flight pattern (e.g., 'Sector Search', 'Expanding Square', 'Continuous Loiter / Orbit', 'Lawnmower Grid Sweep').
3. Required waypoints and search area geometry scaled into the 500m x 500m simulation arena.
4. Target operational altitude, mission duration, required payload, and optical sensor specifications.

### 3D SIMULATION ARENA GUIDELINES:
- Arena Size: 500m x 500m local coordinate system (X: [0, 500], Y: [0, 500]).
- Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters (recommended cruise Z: 50.0 to 90.0m).
- Obstacles & No-Fly Zone:
  * Communication Tower: X in [130, 170], Y in [130, 170], top = 45.0m.
  * Cargo Terminal: X in [280, 340], Y in [150, 210], top = 28.0m.
  * NFZ-Alpha (Sensitive Facility): X in [180, 260], Y in [260, 340], altitude [0.0, 120.0]m.
- Scale real-world distances/radii (e.g. 1.5mi, 5mi) proportionally into the [40, 460] safe corridor inside the 500m x 500m arena.
- Clamp any altitude > 100m (e.g. 400 ft AGL = 121.92m) to 50.0m - 90.0m.
- Never demand 100% coverage over a bounding box overlapping NFZ-Alpha; set achievable min_coverage_area (m^2).

Respond with strict JSON matching this schema:
{
  "mission_type": "string (e.g., 'Tactical SAR', 'Persistent ISR Loiter', 'Comms Relay')",
  "recommended_flight_pattern": "string (e.g., 'Sector Search', 'Lawnmower Grid Sweep', 'Expanding Square', 'Continuous Loiter / Orbit')",
  "required_waypoints": [
    {
      "x": float,
      "y": float,
      "z": float,
      "role": "string (e.g., 'launch', 'sector_apex', 'sweep_turn', 'orbit_point', 'egress')"
    }
  ],
  "search_area": {
    "name": "string",
    "min_x": float,
    "min_y": float,
    "max_x": float,
    "max_y": float,
    "min_coverage_area": float,
    "target_coverage_pct": float
  },
  "target_operational_altitude_m": float,
  "search_sector_radius_km": float,
  "estimated_mission_duration_hours": float,
  "required_payload": "string",
  "recommended_sensor": {
    "name": "string",
    "fov_degrees": float
  },
  "mission_objectives_summary": "string (Clear summary of required waypoints, coverage targets, and mission priorities)"
}
"""


class MissionClarifierAgent(BaseAgent):
    """
    eMCP-SIM Mission Clarifier Agent.
    Infers required waypoints, mission type (ISR, SAR, etc.), flight pattern,
    and target search area parameters from user input.
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Mission Clarifier Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or MISSION_CLARIFIER_SYSTEM_PROMPT,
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

    async def clarify_mission(
        self,
        layman_input: str,
        environmental_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Infers mission type, flight pattern, required waypoints, and sensor/coverage targets."""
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
            "Analyze the user mission input below.\n"
            "Infer the mission type (SAR, ISR, Comms Relay, Grid Sweep, etc.), recommended flight pattern, "
            "required 3D waypoints in the 500m x 500m arena, search area coverage bounds, and payload requirements.\n\n"
            f"MISSION CLARIFICATION CONTEXT:\n{json.dumps(payload, indent=2)}"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)


async def _main():
    agent = MissionClarifierAgent(log_file=None)
    res = await agent.clarify_mission(
        "Perform Search and Rescue within a 5mi radius of launch position."
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
