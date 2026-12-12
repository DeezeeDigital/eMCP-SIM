import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Automatically add project root and agents directory to sys.path
# so that imports succeed when running this file directly from PyCharm, terminal, or any directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AGENTS_DIR = Path(__file__).resolve().parent.parent
for _dir in (_PROJECT_ROOT, _AGENTS_DIR):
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
            from agents.common.base_agent import BaseAgent, clean_json_string
        except ImportError:
            from ..base_agent import BaseAgent, clean_json_string

try:
    from uav_sim.demo import get_environment_constraints
except ImportError:
    get_environment_constraints = None

DEFAULT_SPEC_PATH = _PROJECT_ROOT / "aircraft_specifications.txt"
DEFAULT_LOG_PATH = _PROJECT_ROOT / "mission_clarifier_output.txt"


def read_aircraft_specifications_file(spec_path: Optional[Union[str, Path]] = None) -> str:
    """
    Reads the external aircraft specifications text file from disk.
    No specifications are hardcoded in python code so that the .txt file
    can be freely edited, updated, or expanded with new aircraft.
    """
    path = Path(spec_path) if spec_path else DEFAULT_SPEC_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Aircraft specifications file not found at: {path.resolve()}\n"
            "Please ensure aircraft_specifications.txt exists in the project root."
        )
    return path.read_text(encoding="utf-8")


MISSION_MANAGER_SYSTEM_PROMPT = """You are the UAV Mission Manager & Input Clarifier Agent for autonomous multi-agent UAV operations in ExtendedMCPSIM.

Your responsibilities:
1. INGEST LAYMAN INPUT: Take informal, non-technical mission directives (e.g. search areas, terrain conditions, objectives, environmental notes, operator constraints).
2. CROSS-REFERENCE AIRCRAFT SPECIFICATIONS: Evaluate candidate platforms strictly against the official Aircraft Specifications Document provided in the prompt. Compare flight profiles, turning limits, endurance, range, wind thresholds, payload capacity, and launch/recovery constraints.
3. SELECT THE OPTIMAL UAV: Pick the single best platform from the specifications document that satisfies all mission requirements. Provide a detailed selection rationale and explicitly explain why each alternative candidate was rejected based on its documented limits.
4. SYNTHESIZE TECHNICAL MISSION SPECIFICATION: Convert layman directives into rigorous, quantified engineering parameters that downstream Airspace, Vehicle, and Path Planning agents can execute directly without ambiguity.

### 3D SIMULATION ENVIRONMENT LIMITS & PHYSICS (MUST BE RESPECTED):
- Always honor the `environment_constraints` provided in `environmental_and_operational_context` (arena ground truth below):
  * Arena Size: 500m x 500m local Cartesian coordinate system (X: [0, 500], Y: [0, 500]; +X = East, +Y = North).
  * Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters.
  * Terrain Elevation: Rolling DEM between ~15m and ~35m (mean ~20.4m).
  * Obstacles & No-Fly Zones:
    - Communication Tower: X in [130, 170], Y in [130, 170], top = 45.0m.
    - Cargo Terminal: X in [280, 340], Y in [150, 210], top = 28.0m.
    - NFZ-Alpha (Sensitive Facility): X in [180, 260], Y in [260, 340], altitude [0.0, 120.0]m (area = 6,400 m^2).
  * Trajectory Types: Strictly 'bspline' or 'dubins' ONLY.
  * Heading Convention: Mathematical Cartesian atan2(dy, dx) in degrees (0 = +X East, 90 = +Y North, ±180 = -X West, -90/270 = -Y South).
  * Turning Radius Kinematics: Dubins turns of radius R sweep R meters past turn vertices; parallel U-turn tracks spaced < 2*R or non-collinear segments < 2*R with heading changes force wide ~360-deg loops. Turn vertices must maintain >= R clearance from [20, 480] boundaries.
  * Optical Sensor Footprint: Square frustum swath width W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2). Select altitude Z and sensor FOV from `aircraft_specifications.txt` consistent with required search coverage and track spacing. When the user specifies a target coverage percentage P% over [min_x, max_x] x [min_y, max_y], compute `min_coverage_area = (P / 100.0) * ((max_x - min_x) * (max_y - min_y) - overlapped_nfz_area)` strictly using **scaled [0, 500] arena coordinates** (e.g., [20, 480]x[20, 480] = 211,600 m^2 minus NFZ-Alpha's 6,400 m^2 = 205,200 m^2). NEVER plug unscaled real-world miles/km (e.g. 1.5 mi or 1500m) into pi*r^2 — `min_coverage_area` in this arena can NEVER exceed 250,000 m^2 (and <= 211,600 m^2 inside the geofence).
- COORDINATE & ALTITUDE TRANSLATION: Map real-world coordinates/distances proportionally into the 500m x 500m operational geofence, prefer `target_operational_altitude_m` in [65.0, 95.0]m (inside [20.0, 100.0]m) for wide-area sweeps so the UAV overflies both the 45.0m Communication Tower and 28.0m Cargo Terminal cleanly while maximizing optical swath W, and ensure straight segments between any recommended waypoints form a multi-pass sweep clearing NFZ-Alpha ([180, 260] x [260, 340]) + buffer (e.g., N-S tracks on West X<=165 and East X>=275 corridors connected at Y<=245 or Y>=355).

STRICT OUTPUT SCHEMA (JSON ONLY):
{
  "selected_uav": {
    "group": "string (The group designation from the specifications document)",
    "platform_name": "string (The aircraft name from the specifications document)",
    "selection_rationale": "string (Operational justification matching mission requirements to documented specs and rejecting non-viable platforms)"
  },
  "operational_constraints": {
    "min_turning_radius_m": float,
    "nominal_cruising_speed_mps": float,
    "max_operating_wind_knots": float,
    "max_endurance_hours": float,
    "max_operational_range_km": float,
    "energy_type": "string",
    "deployment_method": "string"
  },
  "technical_mission_specification": {
    "mission_type": "string (e.g. 'Tactical SAR', 'Persistent ISR Loiter', 'Wide-Area Radar Grid Sweep', 'Comms Relay')",
    "recommended_flight_pattern": "string (e.g. 'Sector Search', 'Expanding Square', 'Continuous Loiter / Orbit', 'Lawnmower Grid Sweep')",
    "target_operational_altitude_m": float,
    "search_sector_radius_km": float,
    "estimated_mission_duration_hours": float,
    "required_payload": "string (Description and weight limit from mission requirements and aircraft payload capabilities)",
    "nfz_standoff_distance_m": float,
    "wind_compensation_notes": "string"
  },
  "clarified_technical_prompt": "string (A comprehensive, unambiguous engineering directive containing all constraints and instructions for simulation planners)",
  "key_success_factors": [
    "string (Engineering factor 1)",
    "string (Engineering factor 2)"
  ]
}"""


SELECTOR_SYSTEM_PROMPT = """You are an Aerospace Mission Analyst.
Given a new UAV mission task and a list of candidate historical best-run benchmark scenarios, evaluate which candidate is the most operationally similar analogue.
Consider mission objective (SAR vs ISR), airframe constraints (hand-launch micro vs long-endurance catapult vs heavy-lift rail), and airspace environment (NFZs, wind, terrain).

Output strict JSON:
{
    "selected_scenario_id": int,
    "selection_reasoning": "string (1-2 sentences explaining why this benchmark is the best analogue)"
}"""


class InputClarifierAgent(BaseAgent):
    """
    UAV Mission Manager & Input Clarifier Agent.
    Extends BaseAgent to:
    - Analyze layman user input
    - Dynamically read the aircraft specifications file from disk (no hardcoded specs)
    - Select the optimal UAV platform based on the current specifications file
    - Convert informal input into a quantified, technical mission definition
    - Retain historical benchmark scenario ranking compatibility
    """

    # Do not discover this class as a pytest test suite
    __test__ = False

    def __init__(
        self,
        role_name: str = "UAV Mission Manager",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        spec_path: Optional[Union[str, Path]] = DEFAULT_SPEC_PATH,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or MISSION_MANAGER_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.spec_path = Path(spec_path) if spec_path else DEFAULT_SPEC_PATH
        self.log_file = Path(log_file) if log_file else None

    def get_aircraft_specifications(self) -> str:
        """
        Dynamically reads the external aircraft specifications text file from disk.
        Any edits or additions to the .txt file take effect immediately.
        """
        return read_aircraft_specifications_file(self.spec_path)

    async def generate_response(self, prompt: str, enforce_json: bool = True) -> Dict[str, Any]:
        """Sends prompt to LLM and saves interaction to log file if configured."""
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

    async def clarify_mission(
        self,
        layman_input: str,
        environmental_context: Optional[Dict[str, Any]] = None,
        reference_scenario: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Takes layman/informal mission requirements, dynamically reads the aircraft specifications
        file from disk, selects the best UAV platform, and converts the input into a formal technical plan.
        """
        specs_content = self.get_aircraft_specifications()

        merged_env_context = dict(environmental_context or {})
        if "environment_constraints" not in merged_env_context and get_environment_constraints is not None:
            try:
                merged_env_context["environment_constraints"] = get_environment_constraints()
            except Exception:
                pass

        context_data = {
            "layman_mission_directive": layman_input,
            "environmental_and_operational_context": merged_env_context,
            "reference_historical_scenario": reference_scenario or {},
            "official_aircraft_specifications_document": specs_content,
        }

        prompt = (
            "Analyze the following layman mission request and environmental context.\n"
            "Cross-reference the attached Official Aircraft Specifications Document to select the optimal UAV platform.\n"
            "Convert the request into an unambiguous, technical mission definition according to the schema.\n\n"
            f"MISSION CONTEXT & SPECIFICATIONS:\n{json.dumps(context_data, indent=2)}"
        )

        return await self.generate_response(prompt=prompt, enforce_json=True)

    async def select_best_matching_scenario(
        self,
        current_prompt: str,
        current_scenario: dict,
        candidates: list[Tuple[dict, float]],
    ) -> Tuple[dict, str]:
        """
        Evaluates candidate historical best runs using LLM ranking to choose the best analogue.
        Falls back to highest feature score if only 1 candidate or if ranking fails.
        """
        if not candidates:
            return {}, "No historical benchmarks available."

        if len(candidates) == 1:
            best_bench, score = candidates[0]
            return best_bench, f"Selected benchmark Scenario {best_bench.get('scenario_id')} (feature score: {score:.2f})"

        candidate_summaries = []
        for bench, score in candidates:
            vinfo = bench.get("vehicle_data") or {}
            minfo = bench.get("mission_data") or {}
            candidate_summaries.append({
                "scenario_id": bench.get("scenario_id"),
                "level": bench.get("level"),
                "title": bench.get("title"),
                "prompt": bench.get("prompt"),
                "iterations": bench.get("iterations"),
                "platform": vinfo.get("vehicle_type", "N/A"),
                "pattern": minfo.get("recommended_flight_pattern", "N/A"),
                "feature_similarity_score": score,
            })

        ranking_prompt = json.dumps({
            "current_task": {
                "id": current_scenario.get("id"),
                "level": current_scenario.get("level"),
                "title": current_scenario.get("title"),
                "prompt": current_prompt,
            },
            "candidate_benchmarks": candidate_summaries,
        })

        try:
            messages = [
                {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": ranking_prompt},
            ]
            payload = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "format": "json",
            }

            if self._shared_client is not None and not self._shared_client.is_closed:
                res = await self._shared_client.post(self.ollama_url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    res = await client.post(self.ollama_url, json=payload)

            res.raise_for_status()
            data = json.loads(clean_json_string(res.json().get("message", {}).get("content", "")))
            selected_id = data.get("selected_scenario_id")
            reasoning = data.get("selection_reasoning", "Selected via LLM similarity ranking.")

            for bench, score in candidates:
                if bench.get("scenario_id") == selected_id:
                    return bench, reasoning
        except Exception as e:
            print(f"[{self.role_name}] LLM ranking fallback: {e}")

        best_bench, score = candidates[0]
        return best_bench, f"Selected top candidate Scenario {best_bench.get('scenario_id')} (feature score: {score:.2f})"

    async def clarify_mission_input(
        self,
        current_prompt: str,
        current_scenario: dict,
        similar_benchmark: dict,
        similarity_rationale: str = "",
    ) -> dict:
        """
        Legacy simulator compatibility method:
        Clarifies and enriches the current mission input using the proven benchmark configuration.
        """
        return await self.clarify_mission(
            layman_input=current_prompt,
            environmental_context={
                "scenario_id": current_scenario.get("id"),
                "level": current_scenario.get("level"),
                "title": current_scenario.get("title"),
            },
            reference_scenario={
                "benchmark": similar_benchmark,
                "rationale": similarity_rationale,
            },
        )


# Alias for explicit role name
UAVMissionManagerAgent = InputClarifierAgent


async def _main():
    print("================================================================================")
    print(" UAV Mission Manager & Input Clarifier Agent Demo")
    print("================================================================================")

    agent = InputClarifierAgent()
    specs = agent.get_aircraft_specifications()
    print(f"Agent Role:         {agent.role_name}")
    print(f"Model Name:         {agent.model_name}")
    print(f"Ollama URL:         {agent.ollama_url}")
    print(f"Specs File:         {agent.spec_path.resolve()}")
    print(f"Specs Characters:   {len(specs)}")
    print(f"Log File:           {agent.log_file.resolve() if agent.log_file else 'None'}\n")

    layman_scenarios = [
        {
            "title": "Scenario 1: Tactical Search in Canyon",
            "prompt": "We need to search for two missing hikers trapped in a very narrow, steep mountain gorge with tight turns. We are on foot, so we need something hand-launched from a backpack. Wind is light (10 knots) and we need it in the air for about 45 minutes.",
            "context": {"terrain": "Narrow gorge/canyon", "wind_knots": 10, "required_endurance_hours": 0.75}
        },
        {
            "title": "Scenario 2: Long-Endurance Coastal Surveillance",
            "prompt": "We need continuous 18-hour surveillance over a remote coastal facility to watch for maritime smuggling boats. Winds are blowing at 28 knots. We have catapult launching equipment available.",
            "context": {"terrain": "Maritime coastal", "wind_knots": 28, "required_endurance_hours": 18.0}
        },
        {
            "title": "Scenario 3: Wide-Area Agricultural Sweep with Radar",
            "prompt": "Sweep an entire 80 km rural agricultural delta after a flood. We need to carry a heavy Synthetic Aperture Radar (SAR) sensor package and act as a radio repeater relay.",
            "context": {"terrain": "Wide agricultural delta", "required_payload": "SAR Radar + Radio Relay (50 lbs)", "distance_km": 80}
        }
    ]

    for sc in layman_scenarios:
        print("-" * 80)
        print(f"Running {sc['title']}")
        print(f"Layman Input: \"{sc['prompt']}\"")
        try:
            result = await agent.clarify_mission(
                layman_input=sc["prompt"],
                environmental_context=sc["context"]
            )
            selected = result.get("selected_uav", {})
            specs = result.get("technical_mission_specification", {})
            print(f"-> Selected UAV:   {selected.get('platform_name')} ({selected.get('group')})")
            print(f"-> Rationale:      {selected.get('selection_rationale')}")
            print(f"-> Pattern:        {specs.get('recommended_flight_pattern')}")
            print(f"-> Technical Prompt: {result.get('clarified_technical_prompt')}")
        except Exception as e:
            print(f"Execution error: {e}")
        print()

    if agent.log_file and agent.log_file.exists():
        print(f"All mission interactions successfully saved to: {agent.log_file.resolve()}")


if __name__ == "__main__":
    asyncio.run(_main())
