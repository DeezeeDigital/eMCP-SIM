import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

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

DEFAULT_LOG_PATH = _PROJECT_ROOT / "error_diagnosis_output.txt"

ERROR_DIAGNOSIS_SYSTEM_PROMPT = """You are the Error Diagnosis Agent for ExtendedMCPSIM.
Your responsibility is to analyze simulation rejections or failed simulation runs produced by the
Simulation Executor Agent and determine whether the failure is:
1. "implementation_error" -> Route back to "code_builder" (SimulationParameterAgent):
   Use this when:
   - The simulation configuration/build failed due to missing fields, malformed JSON/types, fewer than 2 waypoints,
     invalid trajectory_type strings, or schema/formatting defects in the generated config; OR
   - The clarified mission constraints are already feasible, and the failure stems from SimulationParameterAgent's
     waypoint construction—such as sparse waypoints causing B-spline overshoot outside the geofence, mismatched
     endpoint heading_deg values, or a single waypoint leg clipping an obstacle/NFZ despite valid mission directives.
2. "parameter_error" -> Route to "input_rewrite" (InputRewriteAgent):
   Use this when the mission-level parameters/constraints themselves are physically or operationally infeasible
   and require revising the mission directive—such as wrong altitude ceiling, insufficient battery/UAV selection,
   impossible search coverage target overlapping NFZ-Alpha, or mission-level standoff/speed conflicts.

### 3D SIMULATION ENVIRONMENT CONSTRAINTS (GROUND TRUTH):
- Arena Size: 500m x 500m local coordinate system (X: [0, 500], Y: [0, 500]).
- Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters.
- Terrain Elevation: ~15m to ~35m.
- Obstacles & No-Fly Zones:
  * Communication Tower: X in [130, 170], Y in [130, 170], top = 45.0m.
  * Cargo Terminal: X in [280, 340], Y in [150, 210], top = 28.0m.
  * NFZ-Alpha (Sensitive Facility): X in [180, 260], Y in [260, 340], altitude [0.0, 120.0]m.
- Supported Trajectory Types: Strictly 'bspline' or 'dubins' ONLY.
- CRITICAL GUIDANCE RULES: NEVER recommend Z > 100.0m (even if the raw user prompt mentions 400 ft / 121.92m), NEVER recommend 'linear' trajectory interpolation, and NEVER require 100% search coverage over a bounding box that overlaps NFZ-Alpha. If `environment_constraints` is present in FAILURE CONTEXT, treat it as authoritative.

Respond with strict JSON matching this schema:
{
  "error_category": "implementation_error" | "parameter_error",
  "route_to": "code_builder" | "input_rewrite",
  "diagnosis_summary": "string (Concise explanation of why the simulation failed or was rejected)",
  "root_causes": ["string (Specific root causes observed)"],
  "corrective_guidance": "string (Actionable fix instructions for the target downstream agent)"
}
"""


class ErrorDiagnosisAgent(BaseAgent):
    """
    Error Diagnosis Agent that extends BaseAgent to:
    - Inspect simulation rejections, runtime errors, and feasibility failures
    - Classify whether the error stems from code/config implementation or simulation parameters
    - Route recovery either back to Code Builder (SimulationParameterAgent) or to InputRewriteAgent
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Error Diagnosis Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or ERROR_DIAGNOSIS_SYSTEM_PROMPT,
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

    @staticmethod
    def _fallback_classification(error_context: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic classification fallback if the LLM response is malformed or unavailable."""
        rejected = bool(error_context.get("rejected"))
        missing = error_context.get("missing_parameters") or []
        val_errors = error_context.get("validation_errors") or []
        error_text = str(error_context.get("error") or "")

        is_schema_or_impl = rejected and (
            bool(missing)
            or any(
                token in " ".join(val_errors + [error_text]).lower()
                for token in (
                    "must be a",
                    "at least 2 waypoints",
                    "unsupported trajectory type",
                    "dictionary",
                    "finite number",
                    "non-empty string",
                )
            )
        )

        if is_schema_or_impl:
            return {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": error_text or "Simulation configuration failed schema/implementation validation.",
                "root_causes": [f"Missing parameter: {p}" for p in missing] + list(val_errors),
                "corrective_guidance": (
                    "Regenerate the complete simulation configuration with all required fields and valid types: "
                    f"{error_text}"
                ),
            }

        summary = error_text or "Simulation failed physical/operational feasibility checks."
        return {
            "error_category": "parameter_error",
            "route_to": "input_rewrite",
            "diagnosis_summary": summary,
            "root_causes": list(val_errors) if val_errors else [summary],
            "corrective_guidance": (
                "Revise mission altitude, waypoint routing, battery/speed profile, or search area bounds "
                "to satisfy airspace, energy, and coverage constraints."
            ),
        }

    def _normalize_diagnosis(
        self,
        raw: Dict[str, Any],
        error_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Normalizes LLM diagnosis output and guarantees valid routing fields."""
        if not isinstance(raw, dict) or "error" in raw:
            return self._fallback_classification(error_context)

        category = str(raw.get("error_category", "")).strip().lower()
        route = str(raw.get("route_to", "")).strip().lower()

        if category not in ("implementation_error", "parameter_error"):
            if route in ("code_builder", "simulation_parameter_agent"):
                category = "implementation_error"
            elif route in ("input_rewrite", "input_rewrite_agent"):
                category = "parameter_error"
            else:
                return self._fallback_classification(error_context)

        expected_route = "code_builder" if category == "implementation_error" else "input_rewrite"
        if route not in ("code_builder", "input_rewrite"):
            route = expected_route

        root_causes = raw.get("root_causes")
        if not isinstance(root_causes, list) or not root_causes:
            root_causes = [str(error_context.get("error") or raw.get("diagnosis_summary") or "Simulation error")]

        return {
            "error_category": category,
            "route_to": route,
            "diagnosis_summary": str(
                raw.get("diagnosis_summary") or error_context.get("error") or "Diagnosis completed."
            ),
            "root_causes": [str(item) for item in root_causes],
            "corrective_guidance": str(
                raw.get("corrective_guidance")
                or "Adjust the configuration or mission constraints based on the identified root causes."
            ),
        }

    async def diagnose_error(
        self,
        error_context: Dict[str, Any],
        simulation_config: Optional[Dict[str, Any]] = None,
        clarified_mission: Optional[Dict[str, Any]] = None,
        environment_constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Determines whether a simulation failure/rejection is an implementation_error
        (routed to code_builder / SimulationParameterAgent) or a parameter_error
        (routed to input_rewrite / InputRewriteAgent).
        """
        payload = {
            "simulation_outcome": {
                "status": error_context.get("status"),
                "rejected": error_context.get("rejected", False),
                "passed": error_context.get("passed", False),
                "error": error_context.get("error"),
                "missing_parameters": error_context.get("missing_parameters", []),
                "validation_errors": error_context.get("validation_errors", []),
                "report_summary": error_context.get("report_summary"),
            },
            "simulation_config": simulation_config or {},
            "clarified_mission": clarified_mission or {},
        }
        if environment_constraints is not None:
            payload["environment_constraints"] = environment_constraints
        prompt = (
            "Diagnose the following UAV simulation rejection or feasibility failure.\n"
            "Classify it strictly as 'implementation_error' (route_to: 'code_builder') or "
            "'parameter_error' (route_to: 'input_rewrite').\n\n"
            f"FAILURE CONTEXT:\n{json.dumps(payload, indent=2)}"
        )
        raw = await self.generate_response(prompt=prompt, enforce_json=True)
        return self._normalize_diagnosis(raw, error_context)


async def _main():
    print("=" * 80)
    print(" Error Diagnosis Agent Demo")
    print("=" * 80)
    agent = ErrorDiagnosisAgent()
    print(f"Agent Role: {agent.role_name}")
    print(f"Model Name: {agent.model_name}")

    sample_error = {
        "status": "REJECTED",
        "rejected": True,
        "passed": False,
        "error": "Missing required simulation parameters: sensor, search_area",
        "missing_parameters": ["sensor", "search_area"],
        "validation_errors": [],
    }
    diagnosis = await agent.diagnose_error(error_context=sample_error)
    print(json.dumps(diagnosis, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
