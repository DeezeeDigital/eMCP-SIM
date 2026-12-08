import asyncio
import json
import re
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

try:
    from agents.mcp_sim.report_pdf import compile_mechanical_insight_pdf
except ImportError:
    from report_pdf import compile_mechanical_insight_pdf

DEFAULT_LOG_PATH = _PROJECT_ROOT / "mechanical_insight_output.txt"
DEFAULT_PDF_DIR = _PROJECT_ROOT / "MCP-SIM-Output"

MECHANICAL_INSIGHT_SYSTEM_PROMPT = """You are the Mechanical Insight Agent for ExtendedMCPSIM.
Your responsibility is to ingest executed UAV simulation feasibility results and telemetry metrics
to generate a clear, interpretable aerospace & mechanical engineering report explaining the simulation outcome.

Evaluate:
1. Spatial & Terrain Clearance: DEM ground clearance, extruded building margins, NFZ separation, and geofence containment.
2. Propulsion & Energy Dynamics: Battery capacity vs. consumed energy, reserve margin compliance, climb/speed power draw.
3. Sensor Coverage & Mission Effectiveness: Optical sensor ground footprint and target search area coverage percentage.
4. Actionable Engineering Insights: Root causes of any remaining limits and concrete physical/trajectory recommendations.

Respond with strict JSON matching this schema:
{
  "overall_assessment": "PASS" | "FAIL",
  "executive_summary": "string (1-2 sentences summarizing simulation results)",
  "clearance_analysis": "string (Terrain, building, NFZ, and geofence clearance interpretation)",
  "energy_analysis": "string (Battery consumption, remaining energy, and reserve margin interpretation)",
  "coverage_analysis": "string (Optical sensor footprint and search area coverage interpretation)",
  "flight_dynamics_insights": "string (Trajectory smoothness, speed, altitude, and endurance observations)",
  "root_causes": ["string (Specific physical/geometric causes of any constraint failures)"],
  "recommended_adjustments": ["string (Actionable engineering recommendations)"],
  "interpretable_report": "string (Human-readable narrative explanation of the simulation results)"
}
"""


class MechanicalInsightAgent(BaseAgent):
    """
    Mechanical Insight Agent that extends BaseAgent to:
    - Consume executed simulation reports and configuration metrics
    - Generate an interpretable engineering report explaining the simulation results
    - Compile a formatted PDF report into the MCP-SIM-Output directory
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Mechanical Insight Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or MECHANICAL_INSIGHT_SYSTEM_PROMPT,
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

    async def generate_report(
        self,
        report_summary: str,
        mission_input: str,
        configuration: Optional[Dict[str, Any]] = None,
        simulation_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates an interpretable mechanical/aerospace engineering report
        explaining the executed simulation results.
        """
        payload = {
            "original_mission_input": mission_input,
            "simulation_metrics": simulation_metrics or {},
            "simulation_configuration": configuration or {},
            "simulation_report_summary": report_summary,
        }
        prompt = (
            "Generate a detailed, interpretable engineering report explaining the following "
            "executed UAV simulation results.\n\n"
            f"SIMULATION EXECUTION DATA:\n{json.dumps(payload, indent=2)}"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)

    def compile_pdf_report(
        self,
        pipeline_data: Dict[str, Any],
        output_path: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Compiles the Mechanical Insight Agent report and simulation telemetry into a
        formatted PDF document. Defaults to saving inside MCP-SIM-Output/.
        """
        if output_path is not None:
            target = Path(output_path)
        else:
            dest_dir = Path(output_dir) if output_dir else DEFAULT_PDF_DIR
            dest_dir.mkdir(parents=True, exist_ok=True)
            sc_id = pipeline_data.get("scenario_id")
            raw_title = (
                pipeline_data.get("stage_2_simulation_parameters", {}).get("mission_name")
                or pipeline_data.get("title")
                or "uav_mission_report"
            )
            slug = re.sub(r"[^a-z0-9]+", "_", str(raw_title).lower()).strip("_") or "uav_mission_report"
            prefix = f"scenario_{sc_id}_" if sc_id is not None else ""
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = dest_dir / f"{prefix}{slug}_{stamp}.pdf"

        return compile_mechanical_insight_pdf(pipeline_data=pipeline_data, output_path=target)


async def _main():
    print("=" * 80)
    print(" Mechanical Insight Agent Demo")
    print("=" * 80)
    agent = MechanicalInsightAgent()
    print(f"Agent Role: {agent.role_name}")
    print(f"Model Name: {agent.model_name}")

    sample_summary = (
        "UAV MISSION FEASIBILITY & VALIDATION REPORT: [PASS]\n"
        "Trajectory Duration: 42.5 s\n"
        "Min Obstacle Clearance: 15.2 m\n"
        "Final SoC: 91.4% (Reserve: 20.0%)\n"
        "Search Coverage: 82.5% (Target: 60.0%)"
    )
    report = await agent.generate_report(
        report_summary=sample_summary,
        mission_input="Survey facility perimeter at 60m altitude.",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
