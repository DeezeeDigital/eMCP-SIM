import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import httpx

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.mcp_sim import (
    InputClarifierAgent,
    SimulationParameterAgent,
    UAVSimulationAgent,
    MechanicalInsightAgent,
    ErrorDiagnosisAgent,
    InputRewriteAgent,
)
from agents.emcp_sim import (
    AirspaceClarifierAgent,
    VehicleClarifierAgent,
    MissionClarifierAgent,
    SynthesisAggregatorAgent,
    PathGenerationAgent,
)
from uav_sim.demo import get_environment_constraints

SAMPLE_INPUTS_PATH = _PROJECT_ROOT / "sample_user_inputs.txt"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "uav_sim" / "output"
DEFAULT_PDF_OUTPUT_DIR = _PROJECT_ROOT / "MCP-SIM-Output"
DEFAULT_EMCP_PDF_OUTPUT_DIR = _PROJECT_ROOT / "eMCP-SIM-Output"
DEFAULT_PIPELINE_LOG = _PROJECT_ROOT / "pipeline_run_output.json"
DEFAULT_EMCP_PIPELINE_LOG = _PROJECT_ROOT / "emcp_pipeline_run_output.json"
DEFAULT_BATCH_LOG = _PROJECT_ROOT / "batch_pipeline_summary.json"
DEFAULT_EMCP_BATCH_LOG = _PROJECT_ROOT / "emcp_batch_pipeline_summary.json"
DEFAULT_MAX_ITERATIONS = 20
DEFAULT_LLM_MODEL = "gemma4:26b"


def normalize_pipeline_choice(choice: str) -> str:
    """Normalizes pipeline architecture selection to 'mcp_sim' or 'emcp_sim'."""
    key = str(choice or "").strip().lower().replace("-", "_")
    if key in ("1", "mcp", "mcp_sim", "mcpsim"):
        return "mcp_sim"
    if key in ("2", "emcp", "emcp_sim", "emcpsim"):
        return "emcp_sim"
    raise ValueError(
        f"Unsupported pipeline architecture '{choice}'. Choose 'mcp_sim' or 'emcp_sim'."
    )


def _snapshot_directory_files(directory: Path) -> Set[Path]:
    """Returns the set of resolved file paths currently inside directory."""
    if not directory.exists():
        return set()
    return {p.resolve() for p in directory.iterdir() if p.is_file()}


def cleanup_run_output_files(
    output_dir: Path,
    preexisting_files: Optional[Set[Path]] = None,
    tracked_files: Optional[List[Optional[str]]] = None,
    exclude_paths: Optional[List[Optional[str]]] = None,
) -> List[Path]:
    """
    Deletes files created inside output_dir (e.g. uav_sim/output) during a single run,
    preserving pre-existing files and excluded paths (e.g. the compiled PDF report).
    """
    if not output_dir.exists():
        return []

    excluded: Set[Path] = {Path(p).resolve() for p in (exclude_paths or []) if p}
    baseline = preexisting_files or set()
    out_dir_resolved = output_dir.resolve()

    candidates: Set[Path] = {
        p.resolve() for p in output_dir.iterdir() if p.is_file() and p.resolve() not in baseline
    }
    for tp in tracked_files or []:
        if tp:
            tp_resolved = Path(tp).resolve()
            if tp_resolved.parent == out_dir_resolved and tp_resolved.is_file():
                candidates.add(tp_resolved)

    deleted: List[Path] = []
    for target in sorted(candidates):
        if target in excluded:
            continue
        try:
            target.unlink(missing_ok=True)
            deleted.append(target)
        except Exception as e:
            print(f"[!] Warning: Could not delete temporary output file {target}: {e}")
    return deleted


def load_sample_inputs(file_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Loads and parses the 35 sample user inputs from sample_user_inputs.txt."""
    path = file_path or SAMPLE_INPUTS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Sample user inputs file not found at: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def display_scenario_menu(scenarios: List[Dict[str, Any]], page_size: int = 35) -> None:
    """Prints a clean, numbered index of scenarios."""
    print("\n" + "=" * 90)
    print(" AVAILABLE SCENARIOS FROM sample_user_inputs.txt")
    print("=" * 90)
    for sc in scenarios[:page_size]:
        sc_id = sc.get("id")
        level = sc.get("level", "")
        title = sc.get("title", "")
        print(f"  [{sc_id:2d}] {level:8s} : {title}")
    print("=" * 90)


async def run_pipeline(
    scenario: Dict[str, Any],
    output_dir: Optional[Path] = None,
    save_visualization: bool = True,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    model_name: str = DEFAULT_LLM_MODEL,
    client: Optional[httpx.AsyncClient] = None,
    pdf_output_dir: Optional[Path] = None,
    save_pdf: bool = True,
    pipeline: str = "mcp_sim",
) -> Dict[str, Any]:
    """
    Executes the complete 6-agent pipeline with closed-loop error diagnosis & recovery:
    1. Input Clarifier Agent -> Infers missing details, matches aircraft specs, selects UAV.
    2. Simulation Parameter Agent (Code Builder) -> Generates concrete 3D simulation parameters.
    3. UAV Simulation Agent (Simulation Executor) -> Runs simulation while monitoring for errors.
    4. Error Diagnosis Agent -> Classifies rejections/failures as implementation_error (-> Code Builder)
       or parameter_error (-> Input Rewrite Agent -> Input Clarifier Agent).
    5. Input Rewrite Agent -> Revises mission/parameter input and resubmits to Input Clarifier Agent.
    6. Mechanical Insight Agent -> Generates an interpretable report explaining the simulation results
       and compiles a formatted PDF report into MCP-SIM-Output.
    """
    if normalize_pipeline_choice(pipeline) == "emcp_sim":
        return await run_emcp_pipeline(
            scenario=scenario,
            output_dir=output_dir,
            save_visualization=save_visualization,
            max_iterations=max_iterations,
            model_name=model_name,
            client=client,
            pdf_output_dir=pdf_output_dir,
            save_pdf=save_pdf,
        )

    pipeline_start = time.perf_counter()
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    preexisting_out_files = _snapshot_directory_files(out_dir)
    created_viz_files: List[Optional[str]] = []

    sc_id = scenario.get("id")
    title = scenario.get("title", "Untitled")
    prompt = scenario.get("prompt", "")

    print("\n" + "#" * 90)
    print(f"  EXECUTING UAV PIPELINE: SCENARIO #{sc_id} - {title.upper()}")
    print("#" * 90)
    print(f"\n[USER INPUT PROMPT]:\n\"{prompt}\"\n")

    clarifier = InputClarifierAgent(model_name=model_name, client=client)
    param_agent = SimulationParameterAgent(model_name=model_name, client=client)
    sim_agent = UAVSimulationAgent(model_name=model_name, client=client)
    error_diagnostician = ErrorDiagnosisAgent(model_name=model_name, client=client)
    input_rewriter = InputRewriteAgent(model_name=model_name, client=client)
    insight_agent = MechanicalInsightAgent(model_name=model_name, client=client)

    env_constraints = get_environment_constraints()
    current_prompt = prompt
    clarified_mission: Dict[str, Any] = {}
    sim_config: Dict[str, Any] = {}
    sim_result: Dict[str, Any] = {}
    builder_feedback: Optional[Dict[str, Any]] = None
    previous_config: Optional[Dict[str, Any]] = None
    need_clarify = True
    iteration_history: List[Dict[str, Any]] = []

    for attempt in range(1, max(1, max_iterations) + 1):
        print(f"\n{'*' * 90}")
        print(f"  PIPELINE ITERATION {attempt}/{max_iterations}")
        print(f"{'*' * 90}")

        # =====================================================================
        # STAGE 1: INPUT CLARIFICATION & UAV PLATFORM SELECTION
        # =====================================================================
        if need_clarify:
            print("=" * 90)
            print(" STAGE 1: Input Clarifier Agent (Mission Clarification & UAV Selection)")
            print("=" * 90)

            print("-> Reading aircraft_specifications.txt and evaluating mission constraints...")
            clarified_mission = await clarifier.clarify_mission(
                layman_input=current_prompt,
                environmental_context={
                    "scenario_id": sc_id,
                    "title": title,
                    "iteration": attempt,
                    "environment_constraints": env_constraints,
                },
            )

            selected_uav = clarified_mission.get("selected_uav", {})
            tech_spec = clarified_mission.get("technical_mission_specification", {})
            op_limits = clarified_mission.get("operational_constraints", {})

            print(f"\n[+] Selected UAV Platform : {selected_uav.get('platform_name')} ({selected_uav.get('group')})")
            print(f"[+] Selection Rationale   : {selected_uav.get('selection_rationale')}")
            print(f"[+] Flight Pattern        : {tech_spec.get('recommended_flight_pattern')}")
            print(f"[+] Turn Radius Limit     : {op_limits.get('min_turning_radius_m')} m")
            print(f"[+] Nominal Cruise Speed  : {op_limits.get('nominal_cruising_speed_mps')} m/s")
            print(f"[+] Wind Limit            : {op_limits.get('max_operating_wind_knots')} knots")
            print(f"[+] Clarified Directive   : {clarified_mission.get('clarified_technical_prompt')}")

        # =====================================================================
        # STAGE 2: SIMULATION PARAMETER GENERATION (CODE BUILDER ROLE)
        # =====================================================================
        print("\n" + "=" * 90)
        print(" STAGE 2: Simulation Parameter Agent (Concrete 3D Parameterization)")
        print("=" * 90)

        print("-> Translating clarified mission into 500m x 500m 3D simulation parameters...")
        sim_config = await param_agent.generate_simulation_parameters(
            clarified_mission,
            error_feedback=builder_feedback,
            previous_config=previous_config,
        )

        waypoints = sim_config.get("waypoints", [])
        uav_spec_data = sim_config.get("uav_spec", {})
        sensor_data = sim_config.get("sensor", {})
        search_data = sim_config.get("search_area", {})

        print(f"\n[+] Planned Waypoints     : {len(waypoints)} 3D points generated")
        for idx, wp in enumerate(waypoints[:4], 1):
            print(f"    - WP {idx}: Pos=({wp['x']:.1f}, {wp['y']:.1f}, {wp['z']:.1f})m, Heading={wp.get('heading_deg', 0):.1f}°, Speed={wp.get('velocity', 15):.1f} m/s")
        if len(waypoints) > 4:
            print(f"    - ... and {len(waypoints) - 4} more waypoints.")
        print(f"[+] Simulated UAV Spec    : {uav_spec_data.get('name')} | Capacity: {uav_spec_data.get('capacity_wh')} Wh | Power: {uav_spec_data.get('power_consumption_watts')} W")
        print(f"[+] Sensor Configuration  : {sensor_data.get('name')} | FOV: {sensor_data.get('fov_degrees')}°")
        print(f"[+] Search Area Boundary  : [{search_data.get('min_x')}, {search_data.get('min_y')}] to [{search_data.get('max_x')}, {search_data.get('max_y')}] | Min Coverage: {search_data.get('min_coverage_area')} m²")

        # =====================================================================
        # STAGE 3: 3D TRAJECTORY & FEASIBILITY SIMULATION (EXECUTOR ROLE)
        # =====================================================================
        print("\n" + "=" * 90)
        print(" STAGE 3: UAV Simulation Agent (Simulation Executor & Error Monitor)")
        print("=" * 90)

        print("-> Running 3D spatial clearance, geofence, battery energy, and optical sensor simulation...")
        sim_result = await sim_agent.run_mission_from_config(
            config=sim_config,
            mission_input=current_prompt,
            output_dir=out_dir,
            save_visualization=save_visualization,
            evaluate_with_llm=False,
        )

        passed = sim_result.get("passed", False)
        rejected = sim_result.get("rejected", False)
        status_str = sim_result.get("status") or ("PASS" if passed else "FAIL")
        print(f"\n[+] Simulation Feasibility Outcome: [{status_str}]")
        if rejected:
            print(f"[!] Simulation Rejected           : {sim_result.get('error')}")
            if sim_result.get("missing_parameters"):
                print(f"[!] Missing Parameters            : {sim_result.get('missing_parameters')}")
        else:
            print(f"[+] Trajectory Duration           : {sim_result.get('trajectory_duration_s')} seconds")
            print(f"[+] Total Trajectory Samples      : {sim_result.get('total_samples')}")

        if sim_result.get("visualization_path"):
            print(f"[+] 3D Visualization Chart Saved  : {sim_result.get('visualization_path')}")
            created_viz_files.append(sim_result.get("visualization_path"))

        attempt_record: Dict[str, Any] = {
            "attempt": attempt,
            "prompt_used": current_prompt,
            "status": status_str,
            "rejected": rejected,
            "passed": passed,
            "error": sim_result.get("error"),
        }

        # Stop immediately if the simulation executed and passed
        if not rejected and passed:
            iteration_history.append(attempt_record)
            break

        # If we have remaining attempts, invoke Error Diagnosis Agent (and Input Rewrite Agent if needed)
        if attempt < max_iterations:
            print("\n" + "=" * 90)
            print(" RECOVERY: Error Diagnosis Agent (Classifying Failure & Routing)")
            print("=" * 90)

            diagnosis = await error_diagnostician.diagnose_error(
                error_context=sim_result,
                simulation_config=sim_config,
                clarified_mission=clarified_mission,
                environment_constraints=env_constraints,
            )
            attempt_record["diagnosis"] = diagnosis
            route_to = diagnosis.get("route_to", "input_rewrite")

            print(f"[+] Error Category        : {diagnosis.get('error_category')}")
            print(f"[+] Routing Decision      : {route_to}")
            print(f"[+] Diagnosis Summary     : {diagnosis.get('diagnosis_summary')}")
            print(f"[+] Corrective Guidance   : {diagnosis.get('corrective_guidance')}")

            if route_to == "code_builder":
                builder_feedback = diagnosis
                previous_config = sim_config
                need_clarify = False
            else:
                print("\n" + "=" * 90)
                print(" RECOVERY: Input Rewrite Agent (Revising Input for Clarifier)")
                print("=" * 90)

                rewrite_result = await input_rewriter.rewrite_input(
                    original_prompt=current_prompt,
                    clarified_mission=clarified_mission,
                    simulation_config=sim_config,
                    diagnosis=diagnosis,
                    report_summary=sim_result.get("report_summary"),
                    environment_constraints=env_constraints,
                )
                attempt_record["rewrite"] = rewrite_result
                current_prompt = rewrite_result["revised_prompt"]
                builder_feedback = None
                previous_config = None
                need_clarify = True

                print(f"[+] Revision Summary      : {rewrite_result.get('revision_summary')}")
                print(f"[+] Revised Prompt        : {current_prompt}")

        iteration_history.append(attempt_record)

    # =====================================================================
    # STAGE 4: MECHANICAL INSIGHT AGENT (INTERPRETABLE REPORT GENERATION)
    # =====================================================================
    passed = sim_result.get("passed", False)
    rejected = sim_result.get("rejected", False)
    status_str = sim_result.get("status") or ("PASS" if passed else "FAIL")

    if not rejected and sim_result.get("report_summary"):
        print("\n" + "=" * 90)
        print(" STAGE 4: Mechanical Insight Agent (Interpretable Simulation Report)")
        print("=" * 90)

        analysis = await insight_agent.generate_report(
            report_summary=sim_result["report_summary"],
            mission_input=current_prompt,
            configuration=sim_config,
            simulation_metrics={
                "status": status_str,
                "passed": passed,
                "trajectory_duration_s": sim_result.get("trajectory_duration_s"),
                "total_samples": sim_result.get("total_samples"),
            },
        )
    else:
        analysis = sim_result.get("analysis", {})

    execution_time_s = round(time.perf_counter() - pipeline_start, 2)

    print("\n--- Mechanical Insight Engineering Report ---")
    print(f"Executive Summary : {analysis.get('executive_summary')}")
    if not rejected:
        print(f"Clearance Analysis: {analysis.get('clearance_analysis')}")
        print(f"Energy Analysis   : {analysis.get('energy_analysis')}")
        print(f"Coverage Analysis : {analysis.get('coverage_analysis')}")
        if analysis.get("flight_dynamics_insights"):
            print(f"Flight Dynamics   : {analysis.get('flight_dynamics_insights')}")
        if analysis.get("interpretable_report"):
            print(f"Report Narrative  : {analysis.get('interpretable_report')}")
    if analysis.get("root_causes"):
        print(f"Root Causes       : {analysis.get('root_causes')}")
    if analysis.get("recommended_adjustments"):
        print(f"Recommendations   : {analysis.get('recommended_adjustments')}")

    pipeline_output: Dict[str, Any] = {
        "pipeline_architecture": "MCP-SIM",
        "scenario_id": sc_id,
        "title": title,
        "model_name": model_name,
        "raw_prompt": prompt,
        "final_prompt": current_prompt,
        "execution_time_s": execution_time_s,
        "total_iterations": len(iteration_history),
        "iteration_history": iteration_history,
        "stage_1_clarified_mission": clarified_mission,
        "stage_2_simulation_parameters": sim_config,
        "stage_3_simulation_result": {
            "status": status_str,
            "rejected": rejected,
            "passed": passed,
            "error": sim_result.get("error"),
            "missing_parameters": sim_result.get("missing_parameters", []),
            "trajectory_duration_s": sim_result.get("trajectory_duration_s"),
            "total_samples": sim_result.get("total_samples"),
            "visualization_path": sim_result.get("visualization_path"),
            "report_summary": sim_result.get("report_summary"),
            "analysis": analysis,
        },
        "stage_4_mechanical_insight": analysis,
    }

    # Compile Mechanical Insight PDF Report
    pdf_report_path: Optional[str] = None
    if save_pdf:
        target_pdf_dir = pdf_output_dir or (DEFAULT_PDF_OUTPUT_DIR if output_dir is None else out_dir)
        try:
            pdf_file = insight_agent.compile_pdf_report(pipeline_output, output_dir=target_pdf_dir)
            pdf_report_path = str(pdf_file.resolve())
            print(f"\n[+] Mechanical Insight PDF Saved  : {pdf_report_path}")
        except Exception as e:
            print(f"[!] Warning: Could not compile Mechanical Insight PDF: {e}")

    pipeline_output["pdf_report_path"] = pdf_report_path

    # Save to JSON log
    try:
        with open(DEFAULT_PIPELINE_LOG, "w", encoding="utf-8") as f:
            json.dump(pipeline_output, f, indent=2)
        print(f"[+] Full pipeline output saved to : {DEFAULT_PIPELINE_LOG.resolve()}")
    except Exception as e:
        print(f"[!] Warning: Could not write pipeline log: {e}")

    cleaned_files = cleanup_run_output_files(
        output_dir=out_dir,
        preexisting_files=preexisting_out_files,
        tracked_files=created_viz_files,
        exclude_paths=[pdf_report_path],
    )
    if cleaned_files:
        print(f"[+] Cleaned up {len(cleaned_files)} run file(s) from {out_dir.resolve()}")

    return pipeline_output


async def run_emcp_pipeline(
    scenario: Dict[str, Any],
    output_dir: Optional[Path] = None,
    save_visualization: bool = True,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    model_name: str = DEFAULT_LLM_MODEL,
    client: Optional[httpx.AsyncClient] = None,
    pdf_output_dir: Optional[Path] = None,
    save_pdf: bool = True,
) -> Dict[str, Any]:
    """
    Executes the eMCP-SIM 9-agent pipeline with parallel clarifiers, conflict synthesis,
    radius-enforcing path generation, and closed-loop error recovery:
    1a. Airspace Clarifier Agent (parallel) -> NFZs, wind, obstacles, environmental impacts.
    1b. Vehicle Clarifier Agent (parallel) -> UAV selection, min turn radius, cruise speed, fuel/energy.
    1c. Mission Clarifier Agent (parallel) -> Mission type, flight pattern, required waypoints, coverage.
    1d. Synthesis & Aggregator Clarifier Agent -> Resolves conflicts across the 3 clarifiers.
    2.  Path Generation Agent -> Enforces turning radii and generates sequence of path segments.
    3.  Simulation Executor Agent (reused UAVSimulationAgent) -> Executes simulation & monitors errors.
    4.  Error Diagnosis Agent (reused) -> Routes implementation errors to Path Generation Agent
        or parameter errors to Input Rewrite Agent (reused) -> loops back to parallel clarifiers.
    5.  Mechanical Insight Agent (reused) -> Generates interpretable report and compiles PDF.
    """
    pipeline_start = time.perf_counter()
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    preexisting_out_files = _snapshot_directory_files(out_dir)
    created_viz_files: List[Optional[str]] = []

    sc_id = scenario.get("id")
    title = scenario.get("title", "Untitled")
    prompt = scenario.get("prompt", "")

    print("\n" + "#" * 90)
    print(f"  EXECUTING eMCP-SIM PIPELINE: SCENARIO #{sc_id} - {title.upper()}")
    print("#" * 90)
    print(f"\n[USER INPUT PROMPT]:\n\"{prompt}\"\n")

    # New eMCP-SIM agents
    airspace_clarifier = AirspaceClarifierAgent(model_name=model_name, client=client)
    vehicle_clarifier = VehicleClarifierAgent(model_name=model_name, client=client)
    mission_clarifier = MissionClarifierAgent(model_name=model_name, client=client)
    synthesis_agent = SynthesisAggregatorAgent(model_name=model_name, client=client)
    path_agent = PathGenerationAgent(model_name=model_name, client=client)

    # Reused MCP-SIM agents
    sim_agent = UAVSimulationAgent(model_name=model_name, client=client)
    error_diagnostician = ErrorDiagnosisAgent(model_name=model_name, client=client)
    input_rewriter = InputRewriteAgent(model_name=model_name, client=client)
    insight_agent = MechanicalInsightAgent(model_name=model_name, client=client)

    env_constraints = get_environment_constraints()
    current_prompt = prompt
    airspace_out: Dict[str, Any] = {}
    vehicle_out: Dict[str, Any] = {}
    mission_out: Dict[str, Any] = {}
    synthesized_mission: Dict[str, Any] = {}
    sim_config: Dict[str, Any] = {}
    sim_result: Dict[str, Any] = {}
    builder_feedback: Optional[Dict[str, Any]] = None
    previous_config: Optional[Dict[str, Any]] = None
    need_clarify = True
    iteration_history: List[Dict[str, Any]] = []

    for attempt in range(1, max(1, max_iterations) + 1):
        print(f"\n{'*' * 90}")
        print(f"  eMCP-SIM ITERATION {attempt}/{max_iterations}")
        print(f"{'*' * 90}")

        # =====================================================================
        # STAGE 1: PARALLEL CLARIFIERS -> SYNTHESIS & AGGREGATOR
        # =====================================================================
        if need_clarify:
            print("=" * 90)
            print(" STAGE 1A-1C: Parallel Airspace, Vehicle & Mission Clarifier Agents")
            print("=" * 90)
            env_ctx = {
                "scenario_id": sc_id,
                "title": title,
                "iteration": attempt,
                "environment_constraints": env_constraints,
            }
            print("-> Running Airspace, Vehicle, and Mission Clarifier Agents in parallel...")
            airspace_out, vehicle_out, mission_out = await asyncio.gather(
                airspace_clarifier.clarify_airspace(
                    layman_input=current_prompt,
                    environmental_context=env_ctx,
                ),
                vehicle_clarifier.clarify_vehicle(
                    layman_input=current_prompt,
                    environmental_context=env_ctx,
                ),
                mission_clarifier.clarify_mission(
                    layman_input=current_prompt,
                    environmental_context=env_ctx,
                ),
            )

            wind_kt = (airspace_out.get("wind_conditions") or {}).get("estimated_wind_knots")
            veh_sel = vehicle_out.get("selected_uav") or {}
            veh_params = vehicle_out.get("vehicle_parameters") or {}
            print(f"[+] Airspace Clarifier    : Wind={wind_kt} kt | NFZs={len(airspace_out.get('no_fly_zones') or [])}")
            print(f"[+] Vehicle Clarifier     : {veh_sel.get('platform_name')} | TurnR={veh_params.get('min_turning_radius_m')} m | Cruise={veh_params.get('nominal_cruising_speed_mps')} m/s")
            print(f"[+] Mission Clarifier     : {mission_out.get('mission_type')} ({mission_out.get('recommended_flight_pattern')}) | WPs={len(mission_out.get('required_waypoints') or [])}")

            print("\n" + "=" * 90)
            print(" STAGE 1D: Synthesis & Aggregator Clarifier Agent (Conflict Resolution)")
            print("=" * 90)
            synthesized_mission = await synthesis_agent.synthesize_clarifications(
                layman_input=current_prompt,
                airspace_clarification=airspace_out,
                vehicle_clarification=vehicle_out,
                mission_clarification=mission_out,
                environmental_context=env_ctx,
            )

            selected_uav = synthesized_mission.get("selected_uav", {})
            tech_spec = synthesized_mission.get("technical_mission_specification", {})
            op_limits = synthesized_mission.get("operational_constraints", {})
            conflicts = synthesized_mission.get("conflict_resolutions") or []

            print(f"[+] Synthesized UAV       : {selected_uav.get('platform_name')} ({selected_uav.get('group')})")
            print(f"[+] Flight Pattern        : {tech_spec.get('recommended_flight_pattern')}")
            print(f"[+] Turn Radius Limit     : {op_limits.get('min_turning_radius_m')} m")
            print(f"[+] Nominal Cruise Speed  : {op_limits.get('nominal_cruising_speed_mps')} m/s")
            print(f"[+] Conflicts Resolved    : {len(conflicts)}")
            for c_item in conflicts[:3]:
                if isinstance(c_item, dict):
                    print(f"    - {c_item.get('conflict')}: {c_item.get('resolution')}")
            print(f"[+] Synthesized Directive : {synthesized_mission.get('clarified_technical_prompt')}")

        # =====================================================================
        # STAGE 2: PATH GENERATION AGENT (RADIUS ENFORCEMENT & SEGMENTS)
        # =====================================================================
        print("\n" + "=" * 90)
        print(" STAGE 2: Path Generation Agent (Radius Enforcement & Path Segments)")
        print("=" * 90)

        print("-> Enforcing turning radii and generating 3D path segments...")
        sim_config = await path_agent.generate_path(
            synthesized_mission=synthesized_mission,
            error_feedback=builder_feedback,
            previous_config=previous_config,
        )

        waypoints = sim_config.get("waypoints", [])
        segments = sim_config.get("path_segments", [])
        uav_spec_data = sim_config.get("uav_spec", {})
        sensor_data = sim_config.get("sensor", {})
        search_data = sim_config.get("search_area", {})

        print(f"\n[+] Trajectory Type       : {sim_config.get('trajectory_type')} (Enforced Min Turn Radius: {sim_config.get('enforced_min_turn_radius_m')} m)")
        print(f"[+] Planned Waypoints     : {len(waypoints)} 3D points | Path Segments: {len(segments)}")
        for idx, wp in enumerate(waypoints[:4], 1):
            print(f"    - WP {idx}: Pos=({wp['x']:.1f}, {wp['y']:.1f}, {wp['z']:.1f})m, Heading={wp.get('heading_deg', 0):.1f}°, Speed={wp.get('velocity', 15):.1f} m/s")
        if len(waypoints) > 4:
            print(f"    - ... and {len(waypoints) - 4} more waypoints.")
        print(f"[+] Simulated UAV Spec    : {uav_spec_data.get('name')} | Capacity: {uav_spec_data.get('capacity_wh')} Wh | Power: {uav_spec_data.get('power_consumption_watts')} W")
        print(f"[+] Sensor Configuration  : {sensor_data.get('name')} | FOV: {sensor_data.get('fov_degrees')}°")
        print(f"[+] Search Area Boundary  : [{search_data.get('min_x')}, {search_data.get('min_y')}] to [{search_data.get('max_x')}, {search_data.get('max_y')}] | Min Coverage: {search_data.get('min_coverage_area')} m²")

        # =====================================================================
        # STAGE 3: SIMULATION EXECUTOR AGENT (REUSED UAVSimulationAgent)
        # =====================================================================
        print("\n" + "=" * 90)
        print(" STAGE 3: Simulation Executor Agent (UAVSimulationAgent)")
        print("=" * 90)

        print("-> Executing 3D spatial clearance, geofence, battery energy, and optical sensor simulation...")
        sim_result = await sim_agent.run_mission_from_config(
            config=sim_config,
            mission_input=current_prompt,
            output_dir=out_dir,
            save_visualization=save_visualization,
            evaluate_with_llm=False,
        )

        passed = sim_result.get("passed", False)
        rejected = sim_result.get("rejected", False)
        status_str = sim_result.get("status") or ("PASS" if passed else "FAIL")
        print(f"\n[+] Simulation Feasibility Outcome: [{status_str}]")
        if rejected:
            print(f"[!] Simulation Rejected           : {sim_result.get('error')}")
            if sim_result.get("missing_parameters"):
                print(f"[!] Missing Parameters            : {sim_result.get('missing_parameters')}")
        else:
            print(f"[+] Trajectory Duration           : {sim_result.get('trajectory_duration_s')} seconds")
            print(f"[+] Total Trajectory Samples      : {sim_result.get('total_samples')}")

        if sim_result.get("visualization_path"):
            print(f"[+] 3D Visualization Chart Saved  : {sim_result.get('visualization_path')}")
            created_viz_files.append(sim_result.get("visualization_path"))

        attempt_record: Dict[str, Any] = {
            "attempt": attempt,
            "prompt_used": current_prompt,
            "status": status_str,
            "rejected": rejected,
            "passed": passed,
            "error": sim_result.get("error"),
        }

        if not rejected and passed:
            iteration_history.append(attempt_record)
            break

        # Closed-loop recovery using reused ErrorDiagnosisAgent and InputRewriteAgent
        if attempt < max_iterations:
            print("\n" + "=" * 90)
            print(" RECOVERY: Error Diagnosis Agent (Classifying Failure & Routing)")
            print("=" * 90)

            diagnosis = await error_diagnostician.diagnose_error(
                error_context=sim_result,
                simulation_config=sim_config,
                clarified_mission=synthesized_mission,
                environment_constraints=env_constraints,
            )
            attempt_record["diagnosis"] = diagnosis
            route_to = diagnosis.get("route_to", "input_rewrite")

            print(f"[+] Error Category        : {diagnosis.get('error_category')}")
            print(f"[+] Routing Decision      : {route_to}")
            print(f"[+] Diagnosis Summary     : {diagnosis.get('diagnosis_summary')}")
            print(f"[+] Corrective Guidance   : {diagnosis.get('corrective_guidance')}")

            if route_to == "code_builder":
                builder_feedback = diagnosis
                previous_config = sim_config
                need_clarify = False
            else:
                print("\n" + "=" * 90)
                print(" RECOVERY: Input Rewrite Agent (Revising Input for Parallel Clarifiers)")
                print("=" * 90)

                rewrite_result = await input_rewriter.rewrite_input(
                    original_prompt=current_prompt,
                    clarified_mission=synthesized_mission,
                    simulation_config=sim_config,
                    diagnosis=diagnosis,
                    report_summary=sim_result.get("report_summary"),
                    environment_constraints=env_constraints,
                )
                attempt_record["rewrite"] = rewrite_result
                current_prompt = rewrite_result["revised_prompt"]
                builder_feedback = None
                previous_config = None
                need_clarify = True

                print(f"[+] Revision Summary      : {rewrite_result.get('revision_summary')}")
                print(f"[+] Revised Prompt        : {current_prompt}")

        iteration_history.append(attempt_record)

    # =====================================================================
    # STAGE 4: MECHANICAL INSIGHT AGENT (REUSED)
    # =====================================================================
    passed = sim_result.get("passed", False)
    rejected = sim_result.get("rejected", False)
    status_str = sim_result.get("status") or ("PASS" if passed else "FAIL")

    if not rejected and sim_result.get("report_summary"):
        print("\n" + "=" * 90)
        print(" STAGE 4: Mechanical Insight Agent (Interpretable Simulation Report)")
        print("=" * 90)

        analysis = await insight_agent.generate_report(
            report_summary=sim_result["report_summary"],
            mission_input=current_prompt,
            configuration=sim_config,
            simulation_metrics={
                "status": status_str,
                "passed": passed,
                "trajectory_duration_s": sim_result.get("trajectory_duration_s"),
                "total_samples": sim_result.get("total_samples"),
            },
        )
    else:
        analysis = sim_result.get("analysis", {})

    execution_time_s = round(time.perf_counter() - pipeline_start, 2)

    print("\n--- Mechanical Insight Engineering Report ---")
    print(f"Executive Summary : {analysis.get('executive_summary')}")
    if not rejected:
        print(f"Clearance Analysis: {analysis.get('clearance_analysis')}")
        print(f"Energy Analysis   : {analysis.get('energy_analysis')}")
        print(f"Coverage Analysis : {analysis.get('coverage_analysis')}")
        if analysis.get("flight_dynamics_insights"):
            print(f"Flight Dynamics   : {analysis.get('flight_dynamics_insights')}")
        if analysis.get("interpretable_report"):
            print(f"Report Narrative  : {analysis.get('interpretable_report')}")
    if analysis.get("root_causes"):
        print(f"Root Causes       : {analysis.get('root_causes')}")
    if analysis.get("recommended_adjustments"):
        print(f"Recommendations   : {analysis.get('recommended_adjustments')}")

    pipeline_output: Dict[str, Any] = {
        "pipeline_architecture": "eMCP-SIM",
        "scenario_id": sc_id,
        "title": title,
        "model_name": model_name,
        "raw_prompt": prompt,
        "final_prompt": current_prompt,
        "execution_time_s": execution_time_s,
        "total_iterations": len(iteration_history),
        "iteration_history": iteration_history,
        "stage_1a_airspace_clarification": airspace_out,
        "stage_1b_vehicle_clarification": vehicle_out,
        "stage_1c_mission_clarification": mission_out,
        "stage_1d_synthesized_mission": synthesized_mission,
        "stage_1_clarified_mission": synthesized_mission,
        "stage_2_simulation_parameters": sim_config,
        "stage_3_simulation_result": {
            "status": status_str,
            "rejected": rejected,
            "passed": passed,
            "error": sim_result.get("error"),
            "missing_parameters": sim_result.get("missing_parameters", []),
            "trajectory_duration_s": sim_result.get("trajectory_duration_s"),
            "total_samples": sim_result.get("total_samples"),
            "visualization_path": sim_result.get("visualization_path"),
            "report_summary": sim_result.get("report_summary"),
            "analysis": analysis,
        },
        "stage_4_mechanical_insight": analysis,
    }

    pdf_report_path: Optional[str] = None
    if save_pdf:
        target_pdf_dir = pdf_output_dir or (DEFAULT_EMCP_PDF_OUTPUT_DIR if output_dir is None else out_dir)
        try:
            pdf_file = insight_agent.compile_pdf_report(pipeline_output, output_dir=target_pdf_dir)
            pdf_report_path = str(pdf_file.resolve())
            print(f"\n[+] Mechanical Insight PDF Saved  : {pdf_report_path}")
        except Exception as e:
            print(f"[!] Warning: Could not compile Mechanical Insight PDF: {e}")

    pipeline_output["pdf_report_path"] = pdf_report_path

    try:
        with open(DEFAULT_EMCP_PIPELINE_LOG, "w", encoding="utf-8") as f:
            json.dump(pipeline_output, f, indent=2)
        print(f"[+] Full eMCP-SIM output saved to : {DEFAULT_EMCP_PIPELINE_LOG.resolve()}")
    except Exception as e:
        print(f"[!] Warning: Could not write eMCP-SIM pipeline log: {e}")

    cleaned_files = cleanup_run_output_files(
        output_dir=out_dir,
        preexisting_files=preexisting_out_files,
        tracked_files=created_viz_files,
        exclude_paths=[pdf_report_path],
    )
    if cleaned_files:
        print(f"[+] Cleaned up {len(cleaned_files)} run file(s) from {out_dir.resolve()}")

    return pipeline_output


async def run_all_scenarios(
    scenarios: Optional[List[Dict[str, Any]]] = None,
    output_dir: Optional[Path] = None,
    save_visualization: bool = True,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    model_name: str = DEFAULT_LLM_MODEL,
    client: Optional[httpx.AsyncClient] = None,
    pdf_output_dir: Optional[Path] = None,
    save_pdf: bool = True,
    pipeline: str = "mcp_sim",
) -> List[Dict[str, Any]]:
    """Runs all scenarios consecutively using the selected pipeline architecture."""
    normalized_pipeline = normalize_pipeline_choice(pipeline)
    arch_label = "eMCP-SIM" if normalized_pipeline == "emcp_sim" else "MCP-SIM"
    scenario_list = scenarios if scenarios is not None else load_sample_inputs()
    total = len(scenario_list)

    batch_start = time.perf_counter()
    print("\n" + "=" * 90)
    print(f" BATCH EXECUTION ({arch_label}): RUNNING ALL {total} SCENARIOS CONSECUTIVELY")
    print("=" * 90)

    results: List[Dict[str, Any]] = []
    for idx, sc in enumerate(scenario_list, 1):
        sc_id = sc.get("id")
        title = sc.get("title", "Untitled")
        print(f"\n>>> [{idx}/{total}] Starting Scenario #{sc_id}: {title} ({arch_label})")
        try:
            res = await run_pipeline(
                scenario=sc,
                output_dir=output_dir,
                save_visualization=save_visualization,
                max_iterations=max_iterations,
                model_name=model_name,
                client=client,
                pdf_output_dir=pdf_output_dir,
                save_pdf=save_pdf,
                pipeline=normalized_pipeline,
            )
            results.append(res)
        except Exception as exc:
            print(f"[!] Scenario #{sc_id} raised an unexpected error: {exc}")
            results.append({
                "pipeline_architecture": arch_label,
                "scenario_id": sc_id,
                "title": title,
                "total_iterations": 0,
                "execution_time_s": 0.0,
                "stage_3_simulation_result": {"status": "ERROR", "passed": False, "rejected": True, "error": str(exc)},
                "pdf_report_path": None,
            })

    batch_elapsed = round(time.perf_counter() - batch_start, 2)
    passed_count = sum(1 for r in results if (r.get("stage_3_simulation_result") or {}).get("passed"))
    failed_count = len(results) - passed_count

    print("\n" + "=" * 90)
    print(f" BATCH EXECUTION SUMMARY ({arch_label})")
    print("=" * 90)
    print(f" Total Scenarios : {len(results)} | Passed: {passed_count} | Failed/Error: {failed_count} | Time: {batch_elapsed}s")
    print("-" * 90)
    for r in results:
        st = (r.get("stage_3_simulation_result") or {}).get("status", "UNKNOWN")
        iters = r.get("total_iterations", 0)
        t_s = r.get("execution_time_s", 0.0)
        print(f"  [#{str(r.get('scenario_id')):2s}] {st:8s} | iters={iters:2d} | {t_s:6.2f}s | {r.get('title')}")
    print("=" * 90)

    batch_log = DEFAULT_EMCP_BATCH_LOG if normalized_pipeline == "emcp_sim" else DEFAULT_BATCH_LOG
    summary_payload = {
        "pipeline_architecture": arch_label,
        "model_name": model_name,
        "total_scenarios": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total_execution_time_s": batch_elapsed,
        "results": results,
    }
    try:
        with open(batch_log, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        print(f"[+] Batch summary saved to: {batch_log.resolve()}")
    except Exception as e:
        print(f"[!] Warning: Could not write batch summary log: {e}")

    return results


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Multi-Agent UAV Mission & Simulation Pipeline"
    )
    parser.add_argument(
        "-i", "--id",
        type=int,
        default=None,
        help="Scenario ID (1 to 35) from sample_user_inputs.txt to run directly."
    )
    parser.add_argument(
        "-a", "--all",
        action="store_true",
        help="Run all 35 scenarios from sample_user_inputs.txt consecutively."
    )
    parser.add_argument(
        "-l", "--list",
        action="store_true",
        help="List all 35 available scenarios and exit."
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run the specified scenario without prompting."
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=f"Maximum number of pipeline retry iterations (default: {DEFAULT_MAX_ITERATIONS})."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help=f"Ollama LLM model name for all pipeline agents (default: {DEFAULT_LLM_MODEL})."
    )
    parser.add_argument(
        "-p", "--pipeline",
        type=str,
        default=None,
        help="Pipeline architecture to run: 'mcp_sim' or 'emcp_sim' (prompts interactively if omitted)."
    )
    return parser.parse_args()


def prompt_pipeline_selection(default: str = "emcp_sim") -> str:
    """Prompts the user interactively to choose between MCP-SIM and eMCP-SIM."""
    print("\nSelect Pipeline Architecture:")
    print("  [1] MCP-SIM   (6-Agent: Input Clarifier -> Parameter Agent -> Simulator -> Insight)")
    print("  [2] eMCP-SIM  (9-Agent: Parallel Airspace/Vehicle/Mission Clarifiers -> Synthesis -> Path Gen -> Simulator -> Insight)")
    while True:
        raw = input(f"Choose pipeline [1=MCP-SIM, 2=eMCP-SIM] (default={'2' if default == 'emcp_sim' else '1'}): ").strip()
        if not raw:
            return default
        try:
            return normalize_pipeline_choice(raw)
        except ValueError as e:
            print(str(e))


async def interactive_main():
    args = parse_arguments()
    scenarios = load_sample_inputs()

    if args.list:
        display_scenario_menu(scenarios)
        return

    # Batch run all 35 scenarios via CLI argument
    if args.all:
        try:
            selected_pipeline = normalize_pipeline_choice(args.pipeline or "mcp_sim")
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        await run_all_scenarios(
            scenarios=scenarios,
            max_iterations=args.max_iterations,
            model_name=args.model,
            pipeline=selected_pipeline,
        )
        return

    # Direct run via CLI argument
    if args.id is not None:
        target = next((s for s in scenarios if s.get("id") == args.id), None)
        if not target:
            print(f"Error: Scenario ID {args.id} not found in {SAMPLE_INPUTS_PATH.name} (Valid IDs: 1 to {len(scenarios)}).")
            sys.exit(1)
        try:
            selected_pipeline = normalize_pipeline_choice(args.pipeline or "mcp_sim")
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        await run_pipeline(
            target,
            max_iterations=args.max_iterations,
            model_name=args.model,
            pipeline=selected_pipeline,
        )
        return

    # Interactive Menu
    print("=" * 90)
    print(" EXTENDED MCPSIM: AUTONOMOUS UAV MULTI-AGENT PIPELINE")
    print(" Architectures: MCP-SIM (6-agent) & eMCP-SIM (9-agent parallel clarifier + synthesis + path gen)")
    print("=" * 90)

    if args.pipeline:
        try:
            selected_pipeline = normalize_pipeline_choice(args.pipeline)
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
    else:
        selected_pipeline = prompt_pipeline_selection(default="emcp_sim")

    display_scenario_menu(scenarios)

    while True:
        try:
            arch_label = "eMCP-SIM" if selected_pipeline == "emcp_sim" else "MCP-SIM"
            choice = input(
                f"\n[{arch_label}] Enter Scenario ID (1-35), 'a' for all 35, 'l' to list, 'r' for random, 'm' to switch mode, or 'q' to quit: "
            ).strip().lower()
            if not choice or choice == "q":
                print("Exiting pipeline. Goodbye!")
                break
            elif choice == "l":
                display_scenario_menu(scenarios)
                continue
            elif choice == "m":
                selected_pipeline = prompt_pipeline_selection(default=selected_pipeline)
                continue
            elif choice in ("a", "all"):
                await run_all_scenarios(
                    scenarios=scenarios,
                    max_iterations=args.max_iterations,
                    model_name=args.model,
                    pipeline=selected_pipeline,
                )
                continue
            elif choice == "r":
                import random
                target = random.choice(scenarios)
            else:
                try:
                    sc_id = int(choice)
                    target = next((s for s in scenarios if s.get("id") == sc_id), None)
                    if not target:
                        print(f"Invalid ID. Please enter a number between 1 and {len(scenarios)}.")
                        continue
                except ValueError:
                    print("Invalid input. Please enter a number or 'q'.")
                    continue

            await run_pipeline(
                target,
                max_iterations=args.max_iterations,
                model_name=args.model,
                pipeline=selected_pipeline,
            )

            again = input("\nRun another scenario? [y/N]: ").strip().lower()
            if again != "y":
                print("Exiting pipeline. Goodbye!")
                break

        except KeyboardInterrupt:
            print("\nPipeline interrupted by user. Exiting.")
            break


def main():
    asyncio.run(interactive_main())


if __name__ == "__main__":
    main()
