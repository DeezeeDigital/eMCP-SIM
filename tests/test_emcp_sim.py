import json
import httpx
import pytest

import main as pipeline_main
from agents.base_agent import BaseAgent
from agents.emcp_sim import (
    AirspaceClarifierAgent,
    VehicleClarifierAgent,
    MissionClarifierAgent,
    SynthesisAggregatorAgent,
    PathGenerationAgent,
    UAVSimulationAgent as EmcpUAVSimulationAgent,
    MechanicalInsightAgent as EmcpMechanicalInsightAgent,
    ErrorDiagnosisAgent as EmcpErrorDiagnosisAgent,
    InputRewriteAgent as EmcpInputRewriteAgent,
)
from agents.mcp_sim import (
    UAVSimulationAgent as McpUAVSimulationAgent,
    MechanicalInsightAgent as McpMechanicalInsightAgent,
    ErrorDiagnosisAgent as McpErrorDiagnosisAgent,
    InputRewriteAgent as McpInputRewriteAgent,
)


def _airspace_reply() -> dict:
    return {
        "geofence_bounds": {
            "x_bounds_m": [20.0, 480.0],
            "y_bounds_m": [20.0, 480.0],
            "min_altitude_m": 20.0,
            "max_altitude_m": 100.0,
        },
        "no_fly_zones": [
            {
                "name": "NFZ-Alpha (Sensitive Facility)",
                "x_bounds_m": [180.0, 260.0],
                "y_bounds_m": [260.0, 340.0],
                "min_altitude_m": 0.0,
                "max_altitude_m": 120.0,
                "notes": "Avoid completely.",
            }
        ],
        "obstacles": [
            {"name": "Communication Tower", "x_bounds_m": [130.0, 170.0], "y_bounds_m": [130.0, 170.0], "top_altitude_m": 45.0},
            {"name": "Cargo Terminal", "x_bounds_m": [280.0, 340.0], "y_bounds_m": [150.0, 210.0], "top_altitude_m": 28.0},
        ],
        "wind_conditions": {
            "estimated_wind_knots": 12.0,
            "gusts_knots": 16.0,
            "wind_direction": "Westerly",
            "turbulence_or_shear": "Light",
        },
        "environmental_impacts": ["Clear mountain air; 45m tower clearance required."],
        "recommended_altitude_band_m": {"min_m": 50.0, "max_m": 90.0, "recommended_cruise_m": 60.0},
        "recommended_standoff_distance_m": 10.0,
        "airspace_notes": "Stay clear of NFZ-Alpha and cruise above 50m.",
    }


def _vehicle_reply() -> dict:
    return {
        "selected_uav": {
            "group": "Group 1",
            "platform_name": "AeroVironment RQ-11B Raven",
            "selection_rationale": "Hand-launched micro-UAV with 20m turning radius.",
        },
        "vehicle_parameters": {
            "min_turning_radius_m": 20.0,
            "nominal_cruising_speed_mps": 18.0,
            "stall_speed_mps": 8.0,
            "fuel_or_energy_consumption": "0.050 kWh/hr",
            "capacity_wh": 75.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20,
            "max_operating_wind_knots": 20.0,
            "max_endurance_hours": 1.5,
            "max_operational_range_km": 10.0,
            "payload_capacity_lbs": 1.5,
            "energy_type": "LiPo Battery",
            "deployment_method": "Hand-launched",
        },
        "candidate_evaluations": [
            {"platform_name": "AeroVironment RQ-11B Raven", "viable": True, "notes": "Matches constraints."}
        ],
        "vehicle_constraints_notes": "Keep total sortie under 1.5 hr and wind <= 20 kt.",
    }


def _mission_reply() -> dict:
    return {
        "mission_type": "Tactical SAR",
        "recommended_flight_pattern": "Sector Search",
        "required_waypoints": [
            {"x": 55.0, "y": 55.0, "z": 60.0, "role": "launch"},
            {"x": 105.0, "y": 185.0, "z": 60.0, "role": "sector_leg"},
            {"x": 200.0, "y": 200.0, "z": 60.0, "role": "sector_turn"},
            {"x": 350.0, "y": 105.0, "z": 60.0, "role": "sector_leg"},
            {"x": 425.0, "y": 250.0, "z": 60.0, "role": "sector_turn"},
            {"x": 380.0, "y": 420.0, "z": 60.0, "role": "egress"},
        ],
        "search_area": {
            "name": "SAR Target Zone",
            "min_x": 50.0,
            "min_y": 50.0,
            "max_x": 450.0,
            "max_y": 450.0,
            "min_coverage_area": 10000.0,
            "target_coverage_pct": 60.0,
        },
        "target_operational_altitude_m": 60.0,
        "search_sector_radius_km": 1.5,
        "estimated_mission_duration_hours": 0.5,
        "required_payload": "Fixed EO/IR Camera",
        "recommended_sensor": {"name": "EO-IR-Micro", "fov_degrees": 70.0},
        "mission_objectives_summary": "Conduct Tactical SAR sector search around perimeter.",
    }


def _synthesis_reply() -> dict:
    return {
        "selected_uav": {
            "group": "Group 1",
            "platform_name": "AeroVironment RQ-11B Raven",
            "selection_rationale": "Synthesized optimal match for 12 kt wind and 20m turn radius.",
        },
        "operational_constraints": {
            "min_turning_radius_m": 20.0,
            "nominal_cruising_speed_mps": 18.0,
            "max_operating_wind_knots": 20.0,
            "max_endurance_hours": 1.5,
            "max_operational_range_km": 10.0,
            "energy_type": "LiPo Battery",
            "deployment_method": "Hand-launched",
            "fuel_or_energy_consumption": "0.050 kWh/hr",
            "capacity_wh": 75.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20,
        },
        "technical_mission_specification": {
            "mission_type": "Tactical SAR",
            "recommended_flight_pattern": "Sector Search",
            "target_operational_altitude_m": 60.0,
            "search_sector_radius_km": 1.5,
            "estimated_mission_duration_hours": 0.5,
            "required_payload": "Fixed EO/IR Camera",
            "nfz_standoff_distance_m": 10.0,
            "wind_compensation_notes": "Compensate for 12 kt westerly wind.",
            "recommended_sensor": {"name": "EO-IR-Micro", "fov_degrees": 70.0},
            "search_area": {
                "name": "SAR Target Zone",
                "min_x": 50.0,
                "min_y": 50.0,
                "max_x": 450.0,
                "max_y": 450.0,
                "min_coverage_area": 10000.0,
            },
            "preliminary_waypoints": _mission_reply()["required_waypoints"],
        },
        "airspace_constraints": {
            "geofence_bounds": _airspace_reply()["geofence_bounds"],
            "no_fly_zones": _airspace_reply()["no_fly_zones"],
            "obstacles": _airspace_reply()["obstacles"],
            "wind_conditions": _airspace_reply()["wind_conditions"],
            "recommended_altitude_band_m": _airspace_reply()["recommended_altitude_band_m"],
        },
        "conflict_resolutions": [
            {
                "conflict": "Requested 400 ft AGL (121.9m) exceeds 100m geofence ceiling.",
                "source_agents": ["Airspace Clarifier Agent", "Mission Clarifier Agent"],
                "resolution": "Clamped target cruise altitude to 60.0m inside [50, 90]m safe band.",
            }
        ],
        "clarified_technical_prompt": "Execute Tactical SAR at 60m altitude with 20m min turn radius avoiding NFZ-Alpha.",
        "key_success_factors": ["Enforce 20m turning radius", "Avoid NFZ-Alpha"],
    }


def _passing_path_config() -> dict:
    return {
        "mission_name": "eMCP Tactical SAR Corridor",
        "trajectory_type": "dubins",
        "enforced_min_turn_radius_m": 20.0,
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 60.0, "y": 60.0, "z": 60.0, "heading_deg": 65.0, "velocity": 18.0},
            {"x": 110.0, "y": 180.0, "z": 60.0, "heading_deg": 15.0, "velocity": 18.0},
            {"x": 200.0, "y": 200.0, "z": 62.0, "heading_deg": -30.0, "velocity": 18.0},
            {"x": 350.0, "y": 100.0, "z": 60.0, "heading_deg": 60.0, "velocity": 18.0},
            {"x": 420.0, "y": 250.0, "z": 58.0, "heading_deg": 105.0, "velocity": 18.0},
            {"x": 380.0, "y": 410.0, "z": 55.0, "heading_deg": 110.0, "velocity": 18.0},
        ],
        "uav_spec": {
            "name": "AeroVironment RQ-11B Raven",
            "capacity_wh": 75.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20,
        },
        "sensor": {"name": "EO-IR-Micro", "fov_degrees": 70.0},
        "search_area": {
            "min_x": 50.0,
            "min_y": 50.0,
            "max_x": 450.0,
            "max_y": 450.0,
            "min_coverage_area": 10000.0,
            "name": "SAR Target Zone",
        },
    }


def _nfz_failing_path_config() -> dict:
    cfg = _passing_path_config()
    cfg["mission_name"] = "NFZ Breach Path"
    cfg["waypoints"] = [
        {"x": 120.0, "y": 240.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
        {"x": 220.0, "y": 300.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
        {"x": 320.0, "y": 360.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
    ]
    return cfg


def test_emcp_exports_reuse_mcp_sim_agents_without_duplication():
    for cls in (
        AirspaceClarifierAgent,
        VehicleClarifierAgent,
        MissionClarifierAgent,
        SynthesisAggregatorAgent,
        PathGenerationAgent,
    ):
        assert isinstance(cls(log_file=None), BaseAgent)

    # Verify reused agents are exact same classes from mcp_sim (no duplicates)
    assert EmcpUAVSimulationAgent is McpUAVSimulationAgent
    assert EmcpMechanicalInsightAgent is McpMechanicalInsightAgent
    assert EmcpErrorDiagnosisAgent is McpErrorDiagnosisAgent
    assert EmcpInputRewriteAgent is McpInputRewriteAgent


@pytest.mark.asyncio
async def test_individual_emcp_clarifiers_and_synthesis(tmp_path):
    captured = {}

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        user_msg = body["messages"][-1]["content"]

        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            captured["airspace"] = user_msg
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            captured["vehicle"] = user_msg
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            captured["mission"] = user_msg
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            captured["synthesis"] = user_msg
            reply = _synthesis_reply()
        else:
            raise AssertionError(f"Unexpected system prompt: {sys_msg[:80]}")

        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        air_agent = AirspaceClarifierAgent(client=client, log_file=tmp_path / "air.log")
        veh_agent = VehicleClarifierAgent(client=client, log_file=tmp_path / "veh.log")
        mis_agent = MissionClarifierAgent(client=client, log_file=tmp_path / "mis.log")
        syn_agent = SynthesisAggregatorAgent(client=client, log_file=tmp_path / "syn.log")

        air_res = await air_agent.clarify_airspace("Search 5mi radius avoiding NFZ.")
        veh_res = await veh_agent.clarify_vehicle("Search 5mi radius hand-launched.")
        mis_res = await mis_agent.clarify_mission("Search 5mi radius at 400 ft AGL.")
        syn_res = await syn_agent.synthesize_clarifications(
            layman_input="Search 5mi radius at 400 ft AGL.",
            airspace_clarification=air_res,
            vehicle_clarification=veh_res,
            mission_clarification=mis_res,
        )

    assert "NFZ-Alpha" in captured["airspace"]
    assert "AeroVironment RQ-11B Raven" in captured["vehicle"]
    assert "environment_constraints" in captured["mission"]
    assert "airspace_clarifier_output" in captured["synthesis"]
    assert syn_res["selected_uav"]["platform_name"] == "AeroVironment RQ-11B Raven"
    assert len(syn_res["conflict_resolutions"]) == 1


@pytest.mark.asyncio
async def test_path_generation_enforces_radii_and_builds_segments():
    raw_cfg = _passing_path_config()

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(raw_cfg)}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        path_agent = PathGenerationAgent(client=client, log_file=None)
        cfg = await path_agent.generate_path(_synthesis_reply())

    assert cfg["trajectory_type"] == "dubins"
    assert cfg["enforced_min_turn_radius_m"] == 20.0
    assert cfg["trajectory_params"]["min_turn_radius"] == 20.0
    assert len(cfg["path_segments"]) == len(cfg["waypoints"]) - 1
    assert all(seg["turn_radius_m"] >= 20.0 for seg in cfg["path_segments"])


@pytest.mark.asyncio
async def test_emcp_pipeline_end_to_end_pass_and_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_pipeline.json")

    seen_roles = []

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            seen_roles.append("airspace")
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            seen_roles.append("vehicle")
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            seen_roles.append("mission")
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            seen_roles.append("synthesis")
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            seen_roles.append("path")
            reply = _passing_path_config()
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            seen_roles.append("insight")
            reply = {
                "overall_assessment": "PASS",
                "executive_summary": "eMCP-SIM trajectory passed all clearance, energy, and coverage checks.",
                "clearance_analysis": "Cleared all structures and NFZ-Alpha.",
                "energy_analysis": "Battery reserve > 20%.",
                "coverage_analysis": "Target search area coverage satisfied.",
                "flight_dynamics_insights": "20m Dubins turning radius enforced cleanly.",
                "root_causes": [],
                "recommended_adjustments": [],
                "interpretable_report": "eMCP-SIM completed safely.",
            }
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenario = {"id": 1, "title": "eMCP-SIM Tactical SAR", "prompt": "Perform Search and Rescue within 5mi radius."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "out",
            save_visualization=False,
            max_iterations=3,
            client=client,
            pipeline="emcp_sim",
        )

    assert result["pipeline_architecture"] == "eMCP-SIM"
    assert set(seen_roles) == {"airspace", "vehicle", "mission", "synthesis", "path", "insight"}
    assert result["total_iterations"] == 1
    assert result["stage_3_simulation_result"]["passed"] is True
    assert len(result["stage_2_simulation_parameters"]["path_segments"]) == 5
    assert result["pdf_report_path"] is not None
    assert (tmp_path / "out") in list(pipeline_main.Path(result["pdf_report_path"]).parents)
    assert (tmp_path / "emcp_pipeline.json").exists()


@pytest.mark.asyncio
async def test_emcp_pipeline_input_rewrite_loops_back_to_parallel_clarifiers(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_rewrite.json")

    counts = {"airspace": 0, "vehicle": 0, "mission": 0, "synthesis": 0, "path": 0, "diagnosis": 0, "rewrite": 0}

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            counts["airspace"] += 1
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            counts["vehicle"] += 1
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            counts["mission"] += 1
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            counts["synthesis"] += 1
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            counts["path"] += 1
            reply = _nfz_failing_path_config() if counts["path"] == 1 else _passing_path_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            counts["diagnosis"] += 1
            reply = {
                "error_category": "parameter_error",
                "route_to": "input_rewrite",
                "diagnosis_summary": "Path entered NFZ-Alpha.",
                "root_causes": ["NFZ_BREACH"],
                "corrective_guidance": "Detour around NFZ-Alpha [180,260]x[260,340].",
            }
        elif sys_msg.startswith("You are the Input Rewrite Agent"):
            counts["rewrite"] += 1
            reply = {
                "revised_prompt": "Perform Search and Rescue detouring around NFZ-Alpha.",
                "revision_summary": "Added NFZ-Alpha detour instruction.",
                "adjusted_constraints": {"airspace_notes": "Avoid NFZ-Alpha"},
            }
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed after rewrite."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenario = {"id": 2, "title": "eMCP-SIM Recovery", "prompt": "Fly directly across center."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_emcp_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "out",
            save_visualization=False,
            max_iterations=3,
            client=client,
        )

    # All 3 clarifiers + synthesis re-invoked after InputRewriteAgent
    assert counts["airspace"] == 2
    assert counts["vehicle"] == 2
    assert counts["mission"] == 2
    assert counts["synthesis"] == 2
    assert counts["path"] == 2
    assert counts["diagnosis"] == 1
    assert counts["rewrite"] == 1
    assert result["total_iterations"] == 2
    assert result["final_prompt"] == "Perform Search and Rescue detouring around NFZ-Alpha."
    assert result["stage_3_simulation_result"]["passed"] is True


@pytest.mark.asyncio
async def test_emcp_pipeline_code_builder_routes_to_path_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_path_retry.json")

    counts = {"airspace": 0, "vehicle": 0, "mission": 0, "synthesis": 0, "path": 0}

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            counts["airspace"] += 1
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            counts["vehicle"] += 1
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            counts["mission"] += 1
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            counts["synthesis"] += 1
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            counts["path"] += 1
            if counts["path"] == 1:
                bad = _passing_path_config()
                del bad["sensor"]["fov_degrees"]
                reply = bad
            else:
                reply = _passing_path_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            reply = {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": "Missing sensor.fov_degrees.",
                "root_causes": ["Missing sensor.fov_degrees"],
                "corrective_guidance": "Include sensor.fov_degrees.",
            }
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed on path retry."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenario = {"id": 3, "title": "eMCP-SIM Path Retry", "prompt": "Perform SAR."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_emcp_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "out",
            save_visualization=False,
            max_iterations=3,
            client=client,
        )

    assert counts["airspace"] == 1
    assert counts["vehicle"] == 1
    assert counts["mission"] == 1
    assert counts["synthesis"] == 1
    assert counts["path"] == 2
    assert result["total_iterations"] == 2
    assert result["stage_3_simulation_result"]["passed"] is True


def test_normalize_pipeline_choice():
    assert pipeline_main.normalize_pipeline_choice("1") == "mcp_sim"
    assert pipeline_main.normalize_pipeline_choice("mcp_sim") == "mcp_sim"
    assert pipeline_main.normalize_pipeline_choice("MCP-SIM") == "mcp_sim"
    assert pipeline_main.normalize_pipeline_choice("2") == "emcp_sim"
    assert pipeline_main.normalize_pipeline_choice("emcp_sim") == "emcp_sim"
    assert pipeline_main.normalize_pipeline_choice("eMCP-SIM") == "emcp_sim"
    with pytest.raises(ValueError):
        pipeline_main.normalize_pipeline_choice("unknown")


@pytest.mark.parametrize(
    "pipeline_arch, expected_label",
    [
        ("eMCP-SIM", "PIPELINE: eMCP-SIM"),
        ("MCP-SIM", "PIPELINE: MCP-SIM"),
    ],
)
def test_pdf_report_clearly_labels_emcp_sim_and_mcp_sim(tmp_path, pipeline_arch, expected_label):
    import pypdfium2 as pdfium

    agent = EmcpMechanicalInsightAgent(log_file=None)
    pipeline_data = {
        "pipeline_architecture": pipeline_arch,
        "scenario_id": 1,
        "title": "Architecture Label Check",
        "model_name": "gemma4:26b",
        "raw_prompt": "Perform Search and Rescue.",
        "execution_time_s": 5.0,
        "total_iterations": 1,
        "iteration_history": [{"attempt": 1, "status": "PASS", "passed": True, "rejected": False}],
        "stage_1_clarified_mission": _synthesis_reply(),
        "stage_2_simulation_parameters": _passing_path_config(),
        "stage_3_simulation_result": {"status": "PASS", "passed": True, "trajectory_duration_s": 30.0, "total_samples": 600},
        "stage_4_mechanical_insight": {"overall_assessment": "PASS", "executive_summary": "Passed."},
    }
    pdf_path = agent.compile_pdf_report(pipeline_data, output_dir=tmp_path)
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        assert len(doc) == 2
        for page_idx in (0, 1):
            text = doc[page_idx].get_textpage().get_text_range()
            assert expected_label in text
    finally:
        doc.close()


@pytest.mark.asyncio
async def test_emcp_pipeline_cleans_up_created_uav_sim_output_files_after_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_cleanup.json")

    sim_out_dir = tmp_path / "uav_sim_output"
    sim_out_dir.mkdir(parents=True, exist_ok=True)
    preexisting = sim_out_dir / "keep_existing.txt"
    preexisting.write_text("do not delete", encoding="utf-8")
    pdf_dir = tmp_path / "pdf_out"

    path_calls = 0

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal path_calls
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            path_calls += 1
            reply = _nfz_failing_path_config() if path_calls == 1 else _passing_path_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            reply = {
                "error_category": "parameter_error",
                "route_to": "input_rewrite",
                "diagnosis_summary": "Entered NFZ-Alpha.",
                "root_causes": ["NFZ_BREACH"],
                "corrective_guidance": "Avoid NFZ-Alpha.",
            }
        elif sys_msg.startswith("You are the Input Rewrite Agent"):
            reply = {"revised_prompt": "Fly safely avoiding NFZ-Alpha.", "revision_summary": "Detoured."}
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenario = {"id": 9, "title": "Cleanup Check", "prompt": "Perform SAR."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_emcp_pipeline(
            scenario=scenario,
            output_dir=sim_out_dir,
            pdf_output_dir=pdf_dir,
            save_visualization=True,
            max_iterations=3,
            client=client,
        )

    assert result["stage_3_simulation_result"]["passed"] is True
    assert result["pdf_report_path"] is not None
    assert pipeline_main.Path(result["pdf_report_path"]).exists()
    # Only the pre-existing file remains in sim_out_dir; all PNGs created during the run were cleaned up
    remaining = [p.name for p in sim_out_dir.iterdir()]
    assert remaining == ["keep_existing.txt"]


@pytest.mark.asyncio
async def test_run_all_scenarios_runs_consecutively_and_writes_batch_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_run.json")
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_BATCH_LOG", tmp_path / "emcp_batch.json")

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            reply = _passing_path_config()
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenarios = [
        {"id": 1, "title": "Scenario One", "prompt": "First SAR mission."},
        {"id": 2, "title": "Scenario Two", "prompt": "Second SAR mission."},
        {"id": 3, "title": "Scenario Three", "prompt": "Third SAR mission."},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        results = await pipeline_main.run_all_scenarios(
            scenarios=scenarios,
            output_dir=tmp_path / "sim_out",
            pdf_output_dir=tmp_path / "pdf_out",
            save_visualization=False,
            save_pdf=False,
            max_iterations=2,
            client=client,
            pipeline="emcp_sim",
        )

    assert [r["scenario_id"] for r in results] == [1, 2, 3]
    assert all(r["stage_3_simulation_result"]["passed"] is True for r in results)
    batch_data = json.loads((tmp_path / "emcp_batch.json").read_text(encoding="utf-8"))
    assert batch_data["total_scenarios"] == 3
    assert batch_data["passed_count"] == 3


@pytest.mark.asyncio
async def test_path_generation_repairs_compass_headings_for_dubins():
    compass_cfg = {
        "mission_name": "ScanEagle Persistent ISR",
        "trajectory_type": "dubins",
        "enforced_min_turn_radius_m": 45.0,
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 65.0, "y": 70.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
            {"x": 65.0, "y": 430.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
            {"x": 155.0, "y": 430.0, "z": 70.0, "heading_deg": 180.0, "velocity": 28.0},
            {"x": 155.0, "y": 70.0, "z": 70.0, "heading_deg": 180.0, "velocity": 28.0},
            {"x": 275.0, "y": 70.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
            {"x": 275.0, "y": 430.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
            {"x": 365.0, "y": 430.0, "z": 70.0, "heading_deg": 180.0, "velocity": 28.0},
            {"x": 365.0, "y": 70.0, "z": 70.0, "heading_deg": 180.0, "velocity": 28.0},
            {"x": 455.0, "y": 70.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
            {"x": 455.0, "y": 430.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
        ],
        "uav_spec": {
            "name": "Boeing Insitu ScanEagle",
            "capacity_wh": 160.0,
            "power_consumption_watts": 170.0,
            "reserve_ratio": 0.20,
        },
        "sensor": {"name": "High-Res EO/IR Gimbal", "fov_degrees": 72.0},
        "search_area": {
            "min_x": 40.0,
            "min_y": 40.0,
            "max_x": 460.0,
            "max_y": 460.0,
            "min_coverage_area": 114660.0,
            "name": "Desert Canyon Border Sector",
        },
    }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(compass_cfg)}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        path_agent = PathGenerationAgent(client=client, log_file=None)
        cfg = await path_agent.generate_path(_synthesis_reply())

    # Compass 0 deg (North) -> Cartesian 90 deg; Compass 180 deg (South) -> Cartesian -90 deg
    assert cfg["waypoints"][0]["heading_deg"] == 90.0
    assert cfg["waypoints"][2]["heading_deg"] == -90.0
    sim_agent = EmcpUAVSimulationAgent(log_file=None)
    report = sim_agent.build_simulation_from_config(cfg).run()
    assert report.passed is True


def test_error_diagnosis_detects_dubins_geometry_and_narrow_fov():
    bad_cfg = {
        "trajectory_type": "dubins",
        "enforced_min_turn_radius_m": 45.0,
        "waypoints": [
            {"x": 30.0, "y": 30.0, "z": 50.0, "heading_deg": 45.0, "velocity": 28.0},
            {"x": 60.0, "y": 60.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
            {"x": 60.0, "y": 440.0, "z": 70.0, "heading_deg": 0.0, "velocity": 28.0},
        ],
        "sensor": {"name": "EO/IR", "fov_degrees": 45.0},
    }
    notes = EmcpErrorDiagnosisAgent._inspect_geometry_diagnostics(bad_cfg)
    joined = "\n".join(notes)
    assert "Cartesian" in joined
    assert "< 2*R" in joined
    assert "within turn radius" in joined
    assert "Sensor FOV is narrow" in joined


@pytest.mark.asyncio
async def test_single_runs_create_separate_run_folders_inside_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_root.json")

    pdf_base = tmp_path / "eMCP-SIM-Output"
    sim_out = tmp_path / "sim_out"

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            reply = _passing_path_config()
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenario = {"id": 4, "title": "Separate Run Folder", "prompt": "Perform SAR."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        res1 = await pipeline_main.run_emcp_pipeline(
            scenario=scenario,
            output_dir=sim_out,
            pdf_output_dir=pdf_base,
            save_visualization=False,
            client=client,
        )
        res2 = await pipeline_main.run_emcp_pipeline(
            scenario=scenario,
            output_dir=sim_out,
            pdf_output_dir=pdf_base,
            save_visualization=False,
            client=client,
        )

    run_dir_1 = pipeline_main.Path(res1["run_output_dir"])
    run_dir_2 = pipeline_main.Path(res2["run_output_dir"])
    assert run_dir_1 != run_dir_2
    assert run_dir_1.parent == pdf_base.resolve()
    assert run_dir_2.parent == pdf_base.resolve()
    assert pipeline_main.Path(res1["pdf_report_path"]).parent == run_dir_1
    assert pipeline_main.Path(res2["pdf_report_path"]).parent == run_dir_2
    assert (run_dir_1 / "emcp_root.json").exists()
    assert (run_dir_2 / "emcp_root.json").exists()


@pytest.mark.asyncio
async def test_batch_runs_create_separate_run_folders_inside_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_run.json")
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_BATCH_LOG", tmp_path / "emcp_batch.json")

    pdf_base = tmp_path / "eMCP-SIM-Output"
    sim_out = tmp_path / "sim_out"

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        if sys_msg.startswith("You are the Airspace Clarifier Agent"):
            reply = _airspace_reply()
        elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
            reply = _vehicle_reply()
        elif sys_msg.startswith("You are the Mission Clarifier Agent"):
            reply = _mission_reply()
        elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
            reply = _synthesis_reply()
        elif sys_msg.startswith("You are the Path Generation Agent"):
            reply = _passing_path_config()
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    scenarios = [
        {"id": 1, "title": "Scenario One", "prompt": "First SAR mission."},
        {"id": 2, "title": "Scenario Two", "prompt": "Second SAR mission."},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        batch1 = await pipeline_main.run_all_scenarios(
            scenarios=scenarios,
            output_dir=sim_out,
            pdf_output_dir=pdf_base,
            save_visualization=False,
            save_pdf=True,
            client=client,
            pipeline="emcp_sim",
        )
        batch2 = await pipeline_main.run_all_scenarios(
            scenarios=scenarios,
            output_dir=sim_out,
            pdf_output_dir=pdf_base,
            save_visualization=False,
            save_pdf=True,
            client=client,
            pipeline="emcp_sim",
        )

    batch1_dirs = {pipeline_main.Path(r["run_output_dir"]) for r in batch1}
    batch2_dirs = {pipeline_main.Path(r["run_output_dir"]) for r in batch2}
    assert len(batch1_dirs) == 1
    assert len(batch2_dirs) == 1
    dir1 = next(iter(batch1_dirs))
    dir2 = next(iter(batch2_dirs))
    assert dir1 != dir2
    assert dir1.parent == pdf_base.resolve()
    assert dir2.parent == pdf_base.resolve()
    assert len(list(dir1.glob("*.pdf"))) == 2
    assert len(list(dir2.glob("*.pdf"))) == 2
    assert (dir1 / "emcp_batch.json").exists()
    assert (dir2 / "emcp_batch.json").exists()


@pytest.mark.asyncio
async def test_both_pipelines_provide_symmetric_physics_and_telemetry(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "mcp_sym.json")
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_sym.json")

    def _run_mock_factory(arch: str):
        captured = {"stage2": [], "diagnosis": [], "rewrite": []}
        stage2_calls = 0

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            nonlocal stage2_calls
            body = json.loads(request.content)
            sys_msg = body["messages"][0]["content"]
            user_msg = body["messages"][-1]["content"]

            if sys_msg.startswith("You are the UAV Mission Manager"):
                reply = {
                    "selected_uav": {"group": "Group 1", "platform_name": "AeroVironment RQ-11B Raven"},
                    "operational_constraints": {"min_turning_radius_m": 20.0, "nominal_cruising_speed_mps": 18.0},
                    "technical_mission_specification": {
                        "mission_type": "Tactical SAR",
                        "recommended_flight_pattern": "Sector Search",
                        "target_operational_altitude_m": 60.0,
                    },
                    "clarified_technical_prompt": "Fly SAR avoiding NFZ-Alpha.",
                }
            elif sys_msg.startswith("You are the Airspace Clarifier Agent"):
                reply = _airspace_reply()
            elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
                reply = _vehicle_reply()
            elif sys_msg.startswith("You are the Mission Clarifier Agent"):
                reply = _mission_reply()
            elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
                reply = _synthesis_reply()
            elif sys_msg.startswith("You are the UAV Simulation Parameter Generator Agent") or sys_msg.startswith(
                "You are the Path Generation Agent"
            ):
                captured["stage2"].append(user_msg)
                stage2_calls += 1
                reply = _nfz_failing_path_config() if stage2_calls == 1 else _passing_path_config()
            elif sys_msg.startswith("You are the Error Diagnosis Agent"):
                captured["diagnosis"].append(user_msg)
                reply = {
                    "error_category": "parameter_error",
                    "route_to": "input_rewrite",
                    "diagnosis_summary": "Path entered NFZ-Alpha.",
                    "root_causes": ["NFZ_BREACH"],
                    "corrective_guidance": "Route clear of NFZ-Alpha.",
                }
            elif sys_msg.startswith("You are the Input Rewrite Agent"):
                captured["rewrite"].append(user_msg)
                reply = {
                    "revised_prompt": "Perform SAR clearing NFZ-Alpha.",
                    "revision_summary": "Detoured around NFZ-Alpha.",
                }
            elif sys_msg.startswith("You are the Mechanical Insight Agent"):
                reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
            else:
                raise AssertionError(f"Unexpected agent call ({arch}): {sys_msg[:80]}")

            return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

        return mock_handler, captured

    scenario = {"id": 7, "title": "Symmetry Check", "prompt": "Fly across the center."}
    mcp_handler, mcp_cap = _run_mock_factory("mcp_sim")
    emcp_handler, emcp_cap = _run_mock_factory("emcp_sim")

    async with httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler)) as client:
        mcp_res = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "mcp_out",
            save_visualization=False,
            save_pdf=False,
            max_iterations=3,
            client=client,
            pipeline="mcp_sim",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(emcp_handler)) as client:
        emcp_res = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "emcp_out",
            save_visualization=False,
            save_pdf=False,
            max_iterations=3,
            client=client,
            pipeline="emcp_sim",
        )

    assert mcp_res["stage_3_simulation_result"]["passed"] is True
    assert emcp_res["stage_3_simulation_result"]["passed"] is True

    for cap in (mcp_cap, emcp_cap):
        assert "ENVIRONMENT CONSTRAINTS & PHYSICS:" in cap["stage2"][0]
        assert "swath_width_formula" in cap["stage2"][0]
        assert "simulation_telemetry" in cap["diagnosis"][0]
        assert "geometric_diagnostics" in cap["diagnosis"][0]
        assert "simulation_telemetry" in cap["rewrite"][0]
        assert "environment_constraints" in cap["rewrite"][0]


@pytest.mark.asyncio
async def test_both_pipelines_pass_prior_failed_attempts_and_coverage_math_symmetrically(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "mcp_hist.json")
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp_hist.json")

    def _run_mock_factory(arch: str):
        captured = {"stage1_sys": [], "stage2_sys": [], "stage2_user": []}
        stage2_calls = 0

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            nonlocal stage2_calls
            body = json.loads(request.content)
            sys_msg = body["messages"][0]["content"]
            user_msg = body["messages"][-1]["content"]

            if sys_msg.startswith("You are the UAV Mission Manager"):
                captured["stage1_sys"].append(sys_msg)
                reply = {
                    "selected_uav": {"group": "Group 1", "platform_name": "AeroVironment RQ-11B Raven"},
                    "operational_constraints": {"min_turning_radius_m": 20.0, "nominal_cruising_speed_mps": 18.0},
                    "technical_mission_specification": {
                        "mission_type": "Tactical SAR",
                        "recommended_flight_pattern": "Sector Search",
                        "target_operational_altitude_m": 60.0,
                    },
                    "clarified_technical_prompt": "Fly SAR avoiding NFZ-Alpha.",
                }
            elif sys_msg.startswith("You are the Airspace Clarifier Agent"):
                reply = _airspace_reply()
            elif sys_msg.startswith("You are the Vehicle Clarifier Agent"):
                reply = _vehicle_reply()
            elif sys_msg.startswith("You are the Mission Clarifier Agent"):
                captured["stage1_sys"].append(sys_msg)
                reply = _mission_reply()
            elif sys_msg.startswith("You are the Synthesis & Aggregator Clarifier Agent"):
                captured["stage1_sys"].append(sys_msg)
                reply = _synthesis_reply()
            elif sys_msg.startswith("You are the UAV Simulation Parameter Generator Agent") or sys_msg.startswith(
                "You are the Path Generation Agent"
            ):
                captured["stage2_sys"].append(sys_msg)
                captured["stage2_user"].append(user_msg)
                stage2_calls += 1
                if stage2_calls < 3:
                    reply = _nfz_failing_path_config()
                else:
                    reply = _passing_path_config()
            elif sys_msg.startswith("You are the Error Diagnosis Agent"):
                reply = {
                    "error_category": "implementation_error",
                    "route_to": "code_builder",
                    "diagnosis_summary": "Segment crossed NFZ-Alpha.",
                    "root_causes": ["CHORD CROSSING"],
                    "corrective_guidance": "Relocate waypoints around NFZ-Alpha.",
                }
            elif sys_msg.startswith("You are the Mechanical Insight Agent"):
                reply = {"overall_assessment": "PASS", "executive_summary": "Passed on attempt 3."}
            else:
                raise AssertionError(f"Unexpected agent call ({arch}): {sys_msg[:80]}")

            return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

        return mock_handler, captured

    scenario = {"id": 11, "title": "Prior Attempts Memory", "prompt": "Perform SAR with 60% coverage."}
    mcp_handler, mcp_cap = _run_mock_factory("mcp_sim")
    emcp_handler, emcp_cap = _run_mock_factory("emcp_sim")

    async with httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler)) as client:
        mcp_res = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "mcp_out",
            save_visualization=False,
            save_pdf=False,
            max_iterations=4,
            client=client,
            pipeline="mcp_sim",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(emcp_handler)) as client:
        emcp_res = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "emcp_out",
            save_visualization=False,
            save_pdf=False,
            max_iterations=4,
            client=client,
            pipeline="emcp_sim",
        )

    assert mcp_res["total_iterations"] == 3 and mcp_res["stage_3_simulation_result"]["passed"] is True
    assert emcp_res["total_iterations"] == 3 and emcp_res["stage_3_simulation_result"]["passed"] is True

    for cap in (mcp_cap, emcp_cap):
        assert any("min_coverage_area =" in s for s in cap["stage1_sys"])
        assert "min_coverage_area =" in cap["stage2_user"][0]
        assert "250,000 m^2" in cap["stage2_user"][0]
        assert "PRIOR FAILED ATTEMPTS FOR THIS MISSION" not in cap["stage2_user"][0]
        assert "PRIOR FAILED ATTEMPTS FOR THIS MISSION" in cap["stage2_user"][1]
        assert '"attempt": 1' in cap["stage2_user"][1]
        assert "PRIOR FAILED ATTEMPTS FOR THIS MISSION" in cap["stage2_user"][2]
        assert '"attempt": 1' in cap["stage2_user"][2]
        assert '"attempt": 2' in cap["stage2_user"][2]


def test_arena_scaling_coverage_prompts_are_symmetric():
    from agents.mcp_sim.agent_input_rewrite import INPUT_REWRITE_SYSTEM_PROMPT
    from agents.mcp_sim.agent_input_clarifier import MISSION_MANAGER_SYSTEM_PROMPT
    from agents.mcp_sim.agent_error_diagnosis import ERROR_DIAGNOSIS_SYSTEM_PROMPT
    from agents.emcp_sim.agent_mission_clarifier import MISSION_CLARIFIER_SYSTEM_PROMPT
    from agents.emcp_sim.agent_synthesis_aggregator import SYNTHESIS_AGGREGATOR_SYSTEM_PROMPT

    assert "NFZ-Alpha" in INPUT_REWRITE_SYSTEM_PROMPT
    assert "[20.0, 100.0]" in INPUT_REWRITE_SYSTEM_PROMPT
    assert "211,600 m^2" in INPUT_REWRITE_SYSTEM_PROMPT
    assert "ARENA COORDINATE & COVERAGE SCALING" in INPUT_REWRITE_SYSTEM_PROMPT
    assert "UNSCALED COVERAGE TARGET" in ERROR_DIAGNOSIS_SYSTEM_PROMPT

    for prompt in (
        MISSION_MANAGER_SYSTEM_PROMPT,
        MISSION_CLARIFIER_SYSTEM_PROMPT,
        SYNTHESIS_AGGREGATOR_SYSTEM_PROMPT,
    ):
        assert "211,600 m^2" in prompt
        assert "250,000 m^2" in prompt
        assert "X<=165" in prompt
        assert "65.0, 95.0" in prompt

    assert "ALTITUDE, SWATH WIDTH & TOWER CLEARANCE" in INPUT_REWRITE_SYSTEM_PROMPT
    assert "ALTITUDE VS SWATH & TOWER CLEARANCE" in ERROR_DIAGNOSIS_SYSTEM_PROMPT

