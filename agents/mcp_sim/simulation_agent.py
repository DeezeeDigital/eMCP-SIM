import asyncio
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Add project root and agents directory to sys.path so direct execution works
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

from uav_sim.models import (
    Waypoint,
    UAVSpecification,
    OpticalSensor,
    SearchArea,
    RasterDEM,
    ExtrudedBuilding,
    NoFlyZone,
    OperationalVolume,
)
from uav_sim.simulation import UAVSimulation
from uav_sim.checker import FeasibilityReport
from uav_sim.demo import (
    create_sample_environment,
    run_passing_scenario,
    run_grid_search_coverage_scenario,
    run_failing_spatial_scenario,
    run_energy_depleted_scenario,
)

DEFAULT_LOG_PATH = _PROJECT_ROOT / "simulation_agent_output.txt"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "uav_sim" / "output"

SIMULATION_AGENT_SYSTEM_PROMPT = """You are the UAV Simulation & Flight Feasibility Agent for ExtendedMCPSIM.
Your responsibilities:
1. MISSION PLANNING & PARAMETERIZATION: Parse user mission requirements into valid, quantified 3D simulation configurations:
   - Waypoints: Ordered list of 3D waypoints [x, y, z, heading_deg, velocity]. Coordinate domain is within 0 to 500m horizontally and 20 to 100m vertically.
   - UAV Specifications: battery capacity (Wh), power consumption (Watts), reserve margin ratio (e.g. 0.20 = 20%).
   - Optical Sensor: Camera field of view (FOV degrees, e.g. 70.0 degrees).
   - Search Area: Bounding box [min_x, min_y, max_x, max_y] and required minimum coverage area (m^2).
   - Clearance & Trajectory: Trajectory type ('bspline' or 'dubins') and safety buffer distance (meters).
2. FEASIBILITY EVALUATION: Ingest simulation feasibility reports (terrain clearance, building proximity, NFZ containment, geofence bounds, battery SoC, and search area coverage) to provide expert aerospace diagnostic reviews.

When generating a simulation plan from a mission prompt, respond with strict JSON matching this schema:
{
  "mission_name": "string",
  "trajectory_type": "bspline",
  "buffer_distance": 10.0,
  "waypoints": [
    {"x": 50.0, "y": 50.0, "z": 55.0, "heading_deg": 45.0, "velocity": 15.0},
    {"x": 100.0, "y": 180.0, "z": 60.0, "heading_deg": 60.0, "velocity": 16.0}
  ],
  "uav_spec": {
    "name": "Surveyor-600",
    "capacity_wh": 60.0,
    "power_consumption_watts": 180.0,
    "reserve_ratio": 0.20
  },
  "sensor": {
    "name": "SurveyCam-4K",
    "fov_degrees": 70.0
  },
  "search_area": {
    "min_x": 50.0,
    "min_y": 50.0,
    "max_x": 450.0,
    "max_y": 450.0,
    "min_coverage_area": 64000.0,
    "name": "Perimeter Surveillance Area"
  }
}

When evaluating a simulation feasibility report, respond with strict JSON matching this schema:
{
  "overall_assessment": "PASS" | "FAIL",
  "executive_summary": "string (1-2 sentences summarizing outcome)",
  "clearance_analysis": "string (Terrain, building, and NFZ clearance observations)",
  "energy_analysis": "string (Battery consumption, remaining energy, and reserve margin assessment)",
  "coverage_analysis": "string (Optical sensor footprint and target search area percentage)",
  "root_causes": ["string (Specific causes of any failures)"],
  "recommended_adjustments": ["string (Actionable waypoint, altitude, battery, or sensor modifications)"]
}
"""


def _is_valid_number(value: Any) -> bool:
    """Returns True if value is a finite real number (excluding booleans)."""
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class UAVSimulationAgent(BaseAgent):
    """
    UAV Simulation Agent that extends BaseAgent to:
    - Accept natural language or structured mission inputs
    - Convert mission objectives into 3D flight trajectory parameters
    - Strictly validate that all required simulation parameters are specified
    - Run the high-fidelity UAVSimulation engine while monitoring for errors
    - Capture spatial clearance, geofence, battery energy, and optical sensor coverage
    - Evaluate simulation outcomes and diagnose flight failures via LLM
    """

    # Tell pytest not to discover this class as a test suite
    __test__ = False

    def __init__(
        self,
        role_name: str = "UAV Simulation Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or SIMULATION_AGENT_SYSTEM_PROMPT,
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

    async def plan_mission_parameters(self, mission_input: str) -> Dict[str, Any]:
        """
        Uses the LLM to translate a natural language mission directive into
        quantified simulation parameters (waypoints, UAV spec, sensor, search area).
        """
        prompt = (
            "Translate the following UAV mission input into a complete simulation configuration.\n"
            "Ensure at least 3 waypoints are planned. Respect operational bounds (0-500m horizontal, 20-100m altitude).\n"
            "Return valid JSON matching the mission plan schema.\n\n"
            f"MISSION INPUT:\n{mission_input}"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)

    @staticmethod
    def validate_config(config: Any) -> Tuple[List[str], List[str]]:
        """
        Validates that all required simulation parameters matching the
        SimulationParameterAgent schema are explicitly specified.
        Returns (missing_parameters, validation_errors).
        """
        missing: List[str] = []
        errors: List[str] = []

        if not isinstance(config, dict):
            return ["config"], ["Simulation configuration must be a dictionary."]

        # Top-level string fields
        for str_key in ("mission_name", "trajectory_type"):
            val = config.get(str_key)
            if str_key not in config or val is None or (isinstance(val, str) and not val.strip()):
                missing.append(str_key)
            elif not isinstance(val, str):
                errors.append(f"{str_key} must be a non-empty string.")

        traj_type = config.get("trajectory_type")
        if isinstance(traj_type, str) and traj_type.strip():
            if traj_type.strip().lower() not in ("bspline", "dubins"):
                errors.append(
                    f"Unsupported trajectory type: '{traj_type}'. Choose 'bspline' or 'dubins'."
                )

        # Top-level numeric field
        if "buffer_distance" not in config or config["buffer_distance"] is None:
            missing.append("buffer_distance")
        elif not _is_valid_number(config["buffer_distance"]):
            errors.append("buffer_distance must be a finite number.")

        # Waypoints
        if "waypoints" not in config or config["waypoints"] is None:
            missing.append("waypoints")
        elif not isinstance(config["waypoints"], list):
            errors.append("waypoints must be a list of waypoint dictionaries.")
        else:
            raw_wps = config["waypoints"]
            if len(raw_wps) < 2:
                errors.append(f"Simulation requires at least 2 waypoints, got {len(raw_wps)}.")
            for idx, wp in enumerate(raw_wps):
                if not isinstance(wp, dict):
                    errors.append(f"waypoints[{idx}] must be a dictionary.")
                    continue
                for wp_key in ("x", "y", "z", "heading_deg", "velocity"):
                    if wp_key not in wp or wp[wp_key] is None:
                        missing.append(f"waypoints[{idx}].{wp_key}")
                    elif not _is_valid_number(wp[wp_key]):
                        errors.append(f"waypoints[{idx}].{wp_key} must be a finite number.")

        # UAV Specification
        if "uav_spec" not in config or config["uav_spec"] is None:
            missing.append("uav_spec")
        elif not isinstance(config["uav_spec"], dict):
            errors.append("uav_spec must be a dictionary.")
        else:
            uav_data = config["uav_spec"]
            uav_name = uav_data.get("name")
            if "name" not in uav_data or uav_name is None or (isinstance(uav_name, str) and not uav_name.strip()):
                missing.append("uav_spec.name")
            elif not isinstance(uav_name, str):
                errors.append("uav_spec.name must be a non-empty string.")

            for uav_key in ("capacity_wh", "power_consumption_watts", "reserve_ratio"):
                if uav_key not in uav_data or uav_data[uav_key] is None:
                    missing.append(f"uav_spec.{uav_key}")
                elif not _is_valid_number(uav_data[uav_key]):
                    errors.append(f"uav_spec.{uav_key} must be a finite number.")

            for opt_key in ("speed_power_coefficient", "climb_power_coefficient"):
                if opt_key in uav_data and uav_data[opt_key] is not None and not _is_valid_number(uav_data[opt_key]):
                    errors.append(f"uav_spec.{opt_key} must be a finite number.")

        # Optical Sensor
        if "sensor" not in config or config["sensor"] is None:
            missing.append("sensor")
        elif not isinstance(config["sensor"], dict):
            errors.append("sensor must be a dictionary.")
        else:
            sensor_data = config["sensor"]
            sensor_name = sensor_data.get("name")
            if "name" not in sensor_data or sensor_name is None or (isinstance(sensor_name, str) and not sensor_name.strip()):
                missing.append("sensor.name")
            elif not isinstance(sensor_name, str):
                errors.append("sensor.name must be a non-empty string.")

            if "fov_degrees" not in sensor_data or sensor_data["fov_degrees"] is None:
                missing.append("sensor.fov_degrees")
            elif not _is_valid_number(sensor_data["fov_degrees"]):
                errors.append("sensor.fov_degrees must be a finite number.")

        # Search Area
        if "search_area" not in config or config["search_area"] is None:
            missing.append("search_area")
        elif not isinstance(config["search_area"], dict):
            errors.append("search_area must be a dictionary.")
        else:
            area_data = config["search_area"]
            area_name = area_data.get("name")
            if "name" not in area_data or area_name is None or (isinstance(area_name, str) and not area_name.strip()):
                missing.append("search_area.name")
            elif not isinstance(area_name, str):
                errors.append("search_area.name must be a non-empty string.")

            for area_key in ("min_x", "min_y", "max_x", "max_y", "min_coverage_area"):
                if area_key not in area_data or area_data[area_key] is None:
                    missing.append(f"search_area.{area_key}")
                elif not _is_valid_number(area_data[area_key]):
                    errors.append(f"search_area.{area_key} must be a finite number.")

        return missing, errors

    @staticmethod
    def _format_validation_error(missing_params: List[str], validation_errors: List[str]) -> str:
        parts = []
        if missing_params:
            parts.append(f"Missing required simulation parameters: {', '.join(missing_params)}")
        if validation_errors:
            parts.append(f"Invalid simulation parameters: {'; '.join(validation_errors)}")
        return " | ".join(parts)

    @staticmethod
    def _build_rejection_response(
        config: Any,
        mission_input: Optional[str],
        missing_params: List[str],
        validation_errors: List[str],
        error_msg: str,
    ) -> Dict[str, Any]:
        input_context = mission_input or (config.get("mission_name") if isinstance(config, dict) else None)
        mission_name = config.get("mission_name") if isinstance(config, dict) else None
        root_causes = [f"Missing required parameter: {p}" for p in missing_params] + list(validation_errors)
        if not root_causes:
            root_causes = [error_msg]

        return {
            "status": "REJECTED",
            "rejected": True,
            "passed": False,
            "error": error_msg,
            "missing_parameters": missing_params,
            "validation_errors": validation_errors,
            "mission_input": input_context,
            "mission_name": mission_name,
            "configuration": config,
            "report_summary": None,
            "trajectory_duration_s": None,
            "total_samples": 0,
            "visualization_path": None,
            "analysis": {
                "overall_assessment": "REJECTED",
                "executive_summary": error_msg,
                "root_causes": root_causes,
                "recommended_adjustments": [
                    "Provide all required simulation parameters (mission_name, trajectory_type, buffer_distance, waypoints, uav_spec, sensor, search_area) and re-run."
                ],
            },
        }

    def build_simulation_from_config(
        self,
        config: Dict[str, Any],
        terrain: Optional[Any] = None,
        obstacles: Optional[List[Any]] = None,
        geofence: Optional[Any] = None,
    ) -> UAVSimulation:
        """
        Constructs a UAVSimulation instance from a configuration dictionary.
        Strictly rejects configurations missing any required simulation parameters.
        Uses sample 3D environment (DEM, buildings, NFZ, geofence) if not specified.
        """
        missing_params, validation_errors = self.validate_config(config)
        if missing_params or validation_errors:
            raise ValueError(self._format_validation_error(missing_params, validation_errors))

        if terrain is None and obstacles is None and geofence is None:
            terrain, obstacles, geofence = create_sample_environment()

        # Parse Waypoints
        waypoints = [
            Waypoint.from_degrees(
                x=float(wp["x"]),
                y=float(wp["y"]),
                z=float(wp["z"]),
                heading_deg=float(wp["heading_deg"]),
                velocity=float(wp["velocity"]),
            )
            for wp in config["waypoints"]
        ]

        # Parse UAV Specification
        uav_data = config["uav_spec"]
        uav_kwargs: Dict[str, Any] = {
            "capacity_wh": float(uav_data["capacity_wh"]),
            "power_consumption_watts": float(uav_data["power_consumption_watts"]),
            "reserve_ratio": float(uav_data["reserve_ratio"]),
            "name": uav_data["name"].strip(),
        }
        if uav_data.get("speed_power_coefficient") is not None:
            uav_kwargs["speed_power_coefficient"] = float(uav_data["speed_power_coefficient"])
        if uav_data.get("climb_power_coefficient") is not None:
            uav_kwargs["climb_power_coefficient"] = float(uav_data["climb_power_coefficient"])
        uav_spec = UAVSpecification.from_watt_hours(**uav_kwargs)

        # Parse Optical Sensor
        sensor_data = config["sensor"]
        sensor = OpticalSensor(
            fov_degrees=float(sensor_data["fov_degrees"]),
            name=sensor_data["name"].strip(),
        )

        # Parse Search Area
        area_data = config["search_area"]
        search_area = SearchArea.from_bounds(
            min_x=float(area_data["min_x"]),
            min_y=float(area_data["min_y"]),
            max_x=float(area_data["max_x"]),
            max_y=float(area_data["max_y"]),
            min_coverage_area=float(area_data["min_coverage_area"]),
            name=area_data["name"].strip(),
        )

        buffer_distance = float(config["buffer_distance"])
        trajectory_type = config["trajectory_type"].strip().lower()
        trajectory_params = config.get("trajectory_params")
        if not isinstance(trajectory_params, dict):
            trajectory_params = None

        return UAVSimulation(
            waypoints=waypoints,
            terrain=terrain,
            obstacles=obstacles,
            geofence=geofence,
            uav_spec=uav_spec,
            sensor=sensor,
            search_area=search_area,
            buffer_distance=buffer_distance,
            trajectory_type=trajectory_type,
            trajectory_params=trajectory_params,
        )

    def execute_simulation(
        self,
        sim: UAVSimulation,
        output_dir: Optional[Union[str, Path]] = None,
        chart_filename: Optional[str] = None,
        chart_title: Optional[str] = None,
    ) -> Tuple[FeasibilityReport, Optional[str]]:
        """
        Runs the simulation pipeline, generates feasibility reports,
        and optionally creates a 3D visualization graphic.
        """
        report = sim.run()

        chart_path = None
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            fname = chart_filename or f"sim_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            chart_path = str(out_path / fname)
            status_tag = f" [{'PASS' if report.passed else 'FAIL'}]"
            title = (chart_title + status_tag) if chart_title else f"UAV Simulation Feasibility: {status_tag}"
            sim.visualize(save_path=chart_path, title=title)

        return report, chart_path

    async def evaluate_simulation_report(
        self,
        report_summary: str,
        mission_input: str,
    ) -> Dict[str, Any]:
        """
        Submits the simulation feasibility summary to the LLM to generate
        an aerospace engineering diagnosis and actionable adjustments.
        """
        prompt = (
            "Analyze the following UAV simulation report against the original mission intent.\n"
            "Assess spatial clearance, geofence adherence, energy consumption, and sensor coverage.\n"
            "Diagnose any root causes of failure and suggest actionable corrections.\n\n"
            f"ORIGINAL MISSION INPUT:\n{mission_input}\n\n"
            f"SIMULATION REPORT:\n{report_summary}"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)

    async def run_mission(
        self,
        mission_input: str,
        output_dir: Optional[Union[str, Path]] = DEFAULT_OUTPUT_DIR,
        save_visualization: bool = True,
    ) -> Dict[str, Any]:
        """
        End-to-end mission execution from natural language:
        1. Translates mission input into simulation configuration via LLM.
        2. Validates that all required parameters are present (rejects if incomplete).
        3. Builds 3D simulation with environment.
        4. Executes flight clearance, energy, and sensor simulation.
        5. Generates 3D visualization chart if requested.
        6. Performs LLM engineering diagnosis of the report.
        """
        config = await self.plan_mission_parameters(mission_input)

        return await self.run_mission_from_config(
            config=config,
            mission_input=mission_input,
            output_dir=output_dir,
            save_visualization=save_visualization,
        )

    async def run_mission_from_config(
        self,
        config: Dict[str, Any],
        mission_input: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = DEFAULT_OUTPUT_DIR,
        save_visualization: bool = True,
        evaluate_with_llm: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs the simulation directly from a structured configuration dictionary
        (e.g., provided by the SimulationParameterAgent).
        Returns a structured rejection response if any required parameters are missing or invalid,
        or if an execution error occurs.
        """
        missing_params, validation_errors = self.validate_config(config)
        if missing_params or validation_errors:
            error_msg = self._format_validation_error(missing_params, validation_errors)
            if isinstance(config, dict) and config.get("error"):
                error_msg = f"{error_msg} (Upstream error: {config['error']})"
            return self._build_rejection_response(
                config=config,
                mission_input=mission_input,
                missing_params=missing_params,
                validation_errors=validation_errors,
                error_msg=error_msg,
            )

        mission_name = config["mission_name"].strip()
        chart_dir = output_dir if save_visualization else None
        mission_slug = mission_name.lower().replace(" ", "_").replace("/", "_")
        chart_file = f"{mission_slug}_{datetime.now().strftime('%H%M%S')}.png" if chart_dir else None

        try:
            sim = self.build_simulation_from_config(config)
            report, chart_path = self.execute_simulation(
                sim=sim,
                output_dir=chart_dir,
                chart_filename=chart_file,
                chart_title=f"Simulation: {mission_name}",
            )
        except Exception as exc:
            return self._build_rejection_response(
                config=config,
                mission_input=mission_input,
                missing_params=[],
                validation_errors=[str(exc)],
                error_msg=str(exc),
            )

        input_context = mission_input or mission_name
        analysis: Dict[str, Any] = {}
        if evaluate_with_llm:
            analysis = await self.evaluate_simulation_report(
                report_summary=report.summary(),
                mission_input=input_context,
            )

        return {
            "status": "PASS" if report.passed else "FAIL",
            "rejected": False,
            "mission_input": input_context,
            "mission_name": mission_name,
            "configuration": config,
            "passed": report.passed,
            "report_summary": report.summary(),
            "simulation_telemetry": report.to_telemetry_dict(),
            "trajectory_duration_s": round(report.trajectory_duration, 2),
            "total_samples": report.total_samples,
            "visualization_path": chart_path,
            "analysis": analysis,
        }

    async def run_preset_scenario(
        self,
        scenario_key: str,
        output_dir: Optional[Union[str, Path]] = DEFAULT_OUTPUT_DIR,
    ) -> Dict[str, Any]:
        """
        Executes one of the standard scenarios from demo.py and evaluates it with the LLM:
        - 'scenario_a': Feasible survey (ALL PASS)
        - 'scenario_b': Search & Rescue grid coverage (PASS)
        - 'scenario_c': Spatial clearance & geofence breach (FAIL)
        - 'scenario_d': Insufficient battery energy (FAIL)
        """
        dem, obstacles, geofence = create_sample_environment()
        out_dir = str(output_dir) if output_dir else str(DEFAULT_OUTPUT_DIR)
        os.makedirs(out_dir, exist_ok=True)

        scenario_map = {
            "scenario_a": (run_passing_scenario, "Scenario A: Feasible Survey with Sensor Coverage"),
            "scenario_b": (run_grid_search_coverage_scenario, "Scenario B: Search & Rescue Grid Coverage"),
            "scenario_c": (run_failing_spatial_scenario, "Scenario C: Clearance and Geofence Breaches"),
            "scenario_d": (run_energy_depleted_scenario, "Scenario D: Battery Depletion Mid-Flight"),
        }

        key = scenario_key.lower().strip()
        if key not in scenario_map:
            raise ValueError(f"Unknown preset scenario '{key}'. Choose from: {list(scenario_map.keys())}")

        func, desc = scenario_map[key]
        report = func(dem, obstacles, geofence, out_dir)

        analysis = await self.evaluate_simulation_report(
            report_summary=report.summary(),
            mission_input=f"Run standard demo preset '{desc}'"
        )

        return {
            "scenario_key": key,
            "description": desc,
            "passed": report.passed,
            "report_summary": report.summary(),
            "analysis": analysis,
        }


async def _main():
    print("=" * 80)
    print(" UAV Simulation Agent Demo (BaseAgent Extension)")
    print("=" * 80)

    agent = UAVSimulationAgent()
    print(f"Agent Role:    {agent.role_name}")
    print(f"Model Name:    {agent.model_name}")
    print(f"Ollama URL:    {agent.ollama_url}")
    print(f"Log File:      {agent.log_file.resolve() if agent.log_file else 'None'}\n")

    mission_request = (
        "Plan and simulate a high-altitude perimeter patrol around the facility. "
        "Keep airspeed at 16 m/s, altitude at 60 meters to stay above the 45m communication tower, "
        "and verify our 60 Wh battery has sufficient reserve to clear all obstacles."
    )

    print(f"User Mission Directive:\n\"{mission_request}\"\n")
    print("-> Running full planning, simulation, and analysis pipeline...")

    result = await agent.run_mission(
        mission_input=mission_request,
        output_dir=DEFAULT_OUTPUT_DIR,
        save_visualization=True
    )

    print("\n" + "=" * 80)
    print(" SIMULATION RESULT SUMMARY")
    print("=" * 80)
    print(f"Mission Name:        {result['mission_name']}")
    if result.get("rejected"):
        print("Feasibility Status:  REJECTED")
        print(f"Rejection Reason:    {result.get('error')}")
        if result.get("missing_parameters"):
            print(f"Missing Parameters:  {result.get('missing_parameters')}")
    else:
        print(f"Feasibility Status:  {'PASS' if result['passed'] else 'FAIL'}")
        print(f"Trajectory Duration: {result['trajectory_duration_s']} seconds")
        if result.get("visualization_path"):
            print(f"Visualization Chart: {result['visualization_path']}")

    analysis = result.get("analysis", {})
    print("\n--- LLM Engineering Analysis ---")
    print(f"Executive Summary:   {analysis.get('executive_summary')}")
    if not result.get("rejected"):
        print(f"Clearance Analysis:  {analysis.get('clearance_analysis')}")
        print(f"Energy Analysis:     {analysis.get('energy_analysis')}")
        print(f"Coverage Analysis:   {analysis.get('coverage_analysis')}")
    if analysis.get("recommended_adjustments"):
        print(f"Recommendations:     {analysis.get('recommended_adjustments')}")

    print("\n" + "=" * 80)
    print(f"All prompts, responses, and simulation summaries saved to: {agent.log_file.resolve()}")


if __name__ == "__main__":
    asyncio.run(_main())
