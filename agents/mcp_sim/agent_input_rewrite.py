import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Add project root and agents directory to sys.path so direct execution works
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AGENTS_DIR = Path(__file__).resolve().parent.parent
_MCP_SIM_DIR = Path(__file__).resolve().parent
for _dir in (_PROJECT_ROOT, _AGENTS_DIR, _MCP_SIM_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import httpx

try:
    from agents.base_agent import BaseAgent
except ImportError:
    try:
        from base_agent import BaseAgent
    except ImportError:
        try:
            from ..base_agent import BaseAgent
        except ImportError:
            from agents.common.base_agent import BaseAgent

DEFAULT_LOG_PATH = _PROJECT_ROOT / "input_rewrite_output.txt"

INPUT_REWRITE_SYSTEM_PROMPT = """You are the Input Rewrite Agent for ExtendedMCPSIM.
Your responsibility is to revise the UAV mission / simulation parameter input when the Error Diagnosis Agent
identifies a failed set of simulation parameters (such as NFZ breaches, obstacle collisions, geofence excursions,
battery depletion, or insufficient search coverage), and prepare a corrected directive for resubmission to the
clarifier stage.

### 3D SIMULATION ENVIRONMENT LIMITS & PHYSICS (GROUND TRUTH):
- Arena Size: 500m x 500m local coordinate system (X: [0, 500], Y: [0, 500], max total area = 250,000 m^2).
- Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters (max geofence area = 460m x 460m = 211,600 m^2; flyable area excluding NFZ-Alpha = 205,200 m^2).
- Terrain Elevation: ~15m to ~35m (mean ~20.4m).
- Obstacles & No-Fly Zones:
  * Communication Tower: X in [130, 170], Y in [130, 170], top = 45.0m.
  * Cargo Terminal: X in [280, 340], Y in [150, 210], top = 28.0m.
  * NFZ-Alpha (Sensitive Facility): X in [180, 260], Y in [260, 340], altitude [0.0, 120.0]m (area = 6,400 m^2).
- Supported Trajectory Types: Strictly 'bspline' or 'dubins' ONLY.
- Optical Sensor Footprint Formula: Square frustum swath width W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2).

When revising the input:
1. Preserve the user's core mission intent and NEVER make constraints stricter or vaguer than `immutable_original_prompt` (e.g., NEVER inflate a 60% coverage target to 75%/90% or replace it with vague 'maximize coverage', NEVER invent wind speeds not present in the original prompt, and NEVER tighten turn radius or standoff requirements unnecessarily).
2. ARENA COORDINATE & COVERAGE SCALING (CRITICAL): Real-world distances/radii in miles or kilometers (e.g., 1.5 mi, 2.4 km, 1500m radius) MUST be scaled down to fit inside the 500m x 500m arena (geofence [20, 480] x [20, 480]). NEVER retain an unscaled km/mile radius as a literal search area in meters or compute pi * r^2 = millions of m^2; state clearly that the search area is mapped into [20, 480] x [20, 480] (total <= 211,600 m^2) and apply the user's coverage percentage strictly to that scaled arena box minus any NFZ-Alpha overlap (so `min_coverage_area` is always <= 211,600 m^2).
3. ALTITUDE, SWATH WIDTH & TOWER CLEARANCE (CRITICAL): Swath width W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2) INCREASES monotonically with altitude Z. NEVER lower `target_altitude_m` (e.g., to 40m-50m) to increase swath width or fix coverage shortfalls—lowering Z SHRINKS swath width and causes 3D collisions with the 45.0m Communication Tower (which requires Z >= 55m + margin to overfly safely). To widen coverage and fly cleanly above Communication Tower (top 45m) and Cargo Terminal (top 28m), raise `target_altitude_m` into [65.0, 95.0]m and/or increase sensor FOV.
4. Apply the physical limits in `environment_constraints` and the telemetry in `simulation_telemetry` and `error_diagnosis`
   (detouring horizontally around NFZ-Alpha [180,260]x[260,340], sizing turn margins inside [20,480] for the vehicle's turning radius,
   aligning speed/platform endurance, and recommending multi-pass parallel grid sweeps clearing NFZ-Alpha when coverage falls short).
5. DO NOT write explicit literal waypoint `(x, y, z)` coordinates into `revised_prompt`. Stage 2 computes concrete waypoints; embedding fixed waypoint coordinates into `revised_prompt` locks downstream agents into colliding paths. Specify constraints and obstacle avoidance zones qualitatively instead.
6. Respect hard system limits: trajectories must stay within Z in [20.0, 100.0]m, use only 'bspline' or 'dubins', and account for NFZ-Alpha exclusions when specifying search coverage targets.
7. If `environment_constraints` or `simulation_telemetry` is included in REVISION CONTEXT, treat it as authoritative ground truth.
8. Produce a clear, self-contained revised mission prompt that the clarifier stage can immediately process.

Respond with strict JSON matching this schema:
{
  "revised_prompt": "string (Rewritten mission directive incorporating all required physical/constraint fixes)",
  "revision_summary": "string (1-2 sentences explaining how the mission input was revised)",
  "adjusted_constraints": {
    "target_altitude_m": float,
    "cruise_speed_mps": float,
    "airspace_notes": "string",
    "energy_and_coverage_notes": "string"
  }
}
"""


class InputRewriteAgent(BaseAgent):
    """
    Input Rewrite Agent that extends BaseAgent to:
    - Consume parameter-error diagnoses and failed simulation reports
    - Revise mission / simulation parameter input so constraints are satisfied
    - Resubmit the revised input back to the clarifier stage
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Input Rewrite Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or INPUT_REWRITE_SYSTEM_PROMPT,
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

    async def rewrite_input(
        self,
        original_prompt: str,
        clarified_mission: Optional[Dict[str, Any]] = None,
        simulation_config: Optional[Dict[str, Any]] = None,
        diagnosis: Optional[Dict[str, Any]] = None,
        report_summary: Optional[str] = None,
        environment_constraints: Optional[Dict[str, Any]] = None,
        simulation_telemetry: Optional[Dict[str, Any]] = None,
        immutable_original_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Revises the mission input based on error diagnosis and simulation results
        so it can be resubmitted to the clarifier stage.
        """
        payload: Dict[str, Any] = {
            "immutable_original_prompt": immutable_original_prompt or original_prompt,
            "original_mission_input": original_prompt,
            "error_diagnosis": diagnosis or {},
            "previous_clarified_mission": clarified_mission or {},
            "previous_simulation_config": simulation_config or {},
            "simulation_report_summary": report_summary,
        }
        if simulation_telemetry is not None:
            payload["simulation_telemetry"] = simulation_telemetry
        if environment_constraints is not None:
            payload["environment_constraints"] = environment_constraints
        prompt = (
            "Revise the UAV mission input below to resolve all diagnosed parameter and feasibility issues "
            "while preserving all original mission constraints in `immutable_original_prompt` (do NOT inflate coverage %, "
            "wind, or hardcode specific waypoint coordinates) so it can be resubmitted to the clarifier stage.\n\n"
            f"REVISION CONTEXT:\n{json.dumps(payload, indent=2)}"
        )
        result = await self.generate_response(prompt=prompt, enforce_json=True)

        if not isinstance(result, dict) or not str(result.get("revised_prompt", "")).strip():
            guidance = ""
            if isinstance(diagnosis, dict):
                guidance = diagnosis.get("corrective_guidance") or diagnosis.get("diagnosis_summary") or ""
            fallback_prompt = (immutable_original_prompt or original_prompt).strip()
            if guidance:
                fallback_prompt = f"{fallback_prompt} Required adjustments: {guidance}"
            return {
                "revised_prompt": fallback_prompt,
                "revision_summary": "Fallback revision appended diagnostic guidance to original prompt.",
                "adjusted_constraints": {},
            }

        return result


async def _main():
    print("=" * 80)
    print(" Input Rewrite Agent Demo")
    print("=" * 80)
    agent = InputRewriteAgent()
    print(f"Agent Role: {agent.role_name}")
    print(f"Model Name: {agent.model_name}")

    result = await agent.rewrite_input(
        original_prompt="Fly a low-altitude search straight across the center at 30m.",
        diagnosis={
            "error_category": "parameter_error",
            "route_to": "input_rewrite",
            "diagnosis_summary": "Path clipped the 45m tower and entered NFZ-Alpha.",
            "corrective_guidance": "Raise altitude above 55m and route outside NFZ-Alpha [180,260]x[260,340].",
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
