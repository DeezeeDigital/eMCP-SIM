import json
import httpx
import pytest

import main as pipeline_main
from agents import (
    BaseAgent,
    MechanicalInsightAgent,
    ErrorDiagnosisAgent,
    InputRewriteAgent,
    SimulationParameterAgent,
)
from agents.mcp_sim import (
    MechanicalInsightAgent as McpMechanicalInsightAgent,
    ErrorDiagnosisAgent as McpErrorDiagnosisAgent,
    InputRewriteAgent as McpInputRewriteAgent,
)


def _sample_clarified_mission() -> dict:
    return {
        "selected_uav": {
            "group": "Group 1",
            "platform_name": "AeroVironment RQ-11B Raven",
            "selection_rationale": "Hand-launch capable and agile.",
        },
        "operational_constraints": {
            "min_turning_radius_m": 20.0,
            "nominal_cruising_speed_mps": 16.0,
            "max_operating_wind_knots": 20.0,
            "max_endurance_hours": 1.5,
            "max_operational_range_km": 10.0,
        },
        "technical_mission_specification": {
            "mission_type": "Tactical SAR",
            "recommended_flight_pattern": "Perimeter Patrol",
            "target_operational_altitude_m": 60.0,
            "search_sector_radius_km": 1.0,
        },
        "clarified_technical_prompt": "Fly safe perimeter patrol avoiding NFZ-Alpha.",
    }


def _passing_sim_config() -> dict:
    return {
        "mission_name": "Safe Corridor Survey",
        "trajectory_type": "bspline",
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 50.0, "y": 50.0, "z": 55.0, "heading_deg": 45.0, "velocity": 15.0},
            {"x": 100.0, "y": 180.0, "z": 60.0, "heading_deg": 60.0, "velocity": 16.0},
            {"x": 200.0, "y": 200.0, "z": 65.0, "heading_deg": 15.0, "velocity": 18.0},
            {"x": 350.0, "y": 100.0, "z": 60.0, "heading_deg": -30.0, "velocity": 16.0},
            {"x": 430.0, "y": 250.0, "z": 55.0, "heading_deg": 75.0, "velocity": 15.0},
            {"x": 380.0, "y": 420.0, "z": 50.0, "heading_deg": 120.0, "velocity": 14.0},
        ],
        "uav_spec": {
            "name": "AeroVironment RQ-11B Raven",
            "capacity_wh": 75.0,
            "power_consumption_watts": 160.0,
            "reserve_ratio": 0.20,
        },
        "sensor": {
            "name": "EO-Camera",
            "fov_degrees": 70.0,
        },
        "search_area": {
            "min_x": 50.0,
            "min_y": 50.0,
            "max_x": 450.0,
            "max_y": 450.0,
            "min_coverage_area": 10000.0,
            "name": "Corridor Zone",
        },
    }


def _nfz_failing_sim_config() -> dict:
    """Valid schema, but flies straight through NFZ-Alpha ([180,260] x [260,340])."""
    cfg = _passing_sim_config()
    cfg["mission_name"] = "NFZ Breach Route"
    cfg["waypoints"] = [
        {"x": 120.0, "y": 240.0, "z": 55.0, "heading_deg": 45.0, "velocity": 16.0},
        {"x": 220.0, "y": 300.0, "z": 55.0, "heading_deg": 45.0, "velocity": 16.0},
        {"x": 320.0, "y": 360.0, "z": 55.0, "heading_deg": 45.0, "velocity": 16.0},
    ]
    return cfg


def test_new_agents_exports_and_inheritance():
    assert MechanicalInsightAgent is McpMechanicalInsightAgent
    assert ErrorDiagnosisAgent is McpErrorDiagnosisAgent
    assert InputRewriteAgent is McpInputRewriteAgent

    assert isinstance(MechanicalInsightAgent(log_file=None), BaseAgent)
    assert isinstance(ErrorDiagnosisAgent(log_file=None), BaseAgent)
    assert isinstance(InputRewriteAgent(log_file=None), BaseAgent)


@pytest.mark.asyncio
async def test_mechanical_insight_agent_generate_report(tmp_path):
    log_file = tmp_path / "insight.log"
    mock_report = {
        "overall_assessment": "PASS",
        "executive_summary": "All clearance, battery, and coverage checks passed.",
        "clearance_analysis": "Maintained >12m clearance from terrain and buildings.",
        "energy_analysis": "Finished with 92% SoC.",
        "coverage_analysis": "Achieved 85% coverage of target area.",
        "flight_dynamics_insights": "Smooth B-spline turns within turn limits.",
        "root_causes": [],
        "recommended_adjustments": [],
        "interpretable_report": "The UAV completed the survey safely within all envelopes.",
    }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(mock_report)}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = MechanicalInsightAgent(client=client, log_file=log_file)
        result = await agent.generate_report(
            report_summary="STATUS: PASS",
            mission_input="Survey facility.",
            configuration=_passing_sim_config(),
            simulation_metrics={"passed": True, "trajectory_duration_s": 40.0},
        )

    assert result["overall_assessment"] == "PASS"
    assert "completed the survey" in result["interpretable_report"]
    assert log_file.exists()


@pytest.mark.asyncio
async def test_error_diagnosis_agent_routes_implementation_and_parameter_errors(tmp_path):
    log_file = tmp_path / "diagnosis.log"

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        if "missing_parameters" in prompt and "sensor" in prompt:
            reply = {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": "Generated config omitted sensor.",
                "root_causes": ["Missing sensor field"],
                "corrective_guidance": "Include sensor object in generated parameters.",
            }
        else:
            reply = {
                "error_category": "parameter_error",
                "route_to": "input_rewrite",
                "diagnosis_summary": "Flight path violated NFZ-Alpha.",
                "root_causes": ["NFZ_BREACH"],
                "corrective_guidance": "Route around [180,260]x[260,340].",
            }
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = ErrorDiagnosisAgent(client=client, log_file=log_file)

        impl_diag = await agent.diagnose_error(
            error_context={
                "status": "REJECTED",
                "rejected": True,
                "error": "Missing required simulation parameters: sensor",
                "missing_parameters": ["sensor"],
            }
        )
        assert impl_diag["error_category"] == "implementation_error"
        assert impl_diag["route_to"] == "code_builder"

        param_diag = await agent.diagnose_error(
            error_context={
                "status": "FAIL",
                "rejected": False,
                "passed": False,
                "report_summary": "NFZ_BREACH on NFZ-Alpha",
            }
        )
        assert param_diag["error_category"] == "parameter_error"
        assert param_diag["route_to"] == "input_rewrite"

    assert log_file.exists()


@pytest.mark.asyncio
async def test_error_diagnosis_agent_fallback_on_llm_error():
    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content="LLM offline")

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = ErrorDiagnosisAgent(client=client, log_file=None)
        diag = await agent.diagnose_error(
            error_context={
                "status": "REJECTED",
                "rejected": True,
                "error": "Missing required simulation parameters: sensor",
                "missing_parameters": ["sensor"],
            }
        )

    assert diag["error_category"] == "implementation_error"
    assert diag["route_to"] == "code_builder"


@pytest.mark.asyncio
async def test_input_rewrite_agent_and_fallback(tmp_path):
    log_file = tmp_path / "rewrite.log"

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        reply = {
            "revised_prompt": "Fly perimeter search at 60m altitude avoiding NFZ-Alpha.",
            "revision_summary": "Added NFZ avoidance and raised altitude.",
            "adjusted_constraints": {"target_altitude_m": 60.0},
        }
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = InputRewriteAgent(client=client, log_file=log_file)
        rewritten = await agent.rewrite_input(
            original_prompt="Search the center at 25m.",
            diagnosis={"diagnosis_summary": "Too low and entered NFZ."},
        )

    assert "avoiding NFZ-Alpha" in rewritten["revised_prompt"]
    assert log_file.exists()

    async def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content="Server down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
        agent = InputRewriteAgent(client=client, log_file=None)
        fallback = await agent.rewrite_input(
            original_prompt="Search the center.",
            diagnosis={"corrective_guidance": "Avoid NFZ-Alpha."},
        )

    assert "Search the center." in fallback["revised_prompt"]
    assert "Avoid NFZ-Alpha." in fallback["revised_prompt"]


@pytest.mark.asyncio
async def test_parameter_agent_accepts_error_feedback():
    captured_prompts = []

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(_passing_sim_config())}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = SimulationParameterAgent(client=client, log_file=None)
        cfg = await agent.generate_simulation_parameters(
            _sample_clarified_mission(),
            error_feedback={"error_category": "implementation_error", "corrective_guidance": "Use bspline."},
            previous_config={"trajectory_type": "spiral"},
        )

    assert cfg["trajectory_type"] == "bspline"
    assert "PREVIOUS CONFIGURATION FAILED" in captured_prompts[0]
    assert "Use bspline." in captured_prompts[0]


@pytest.mark.asyncio
async def test_pipeline_code_builder_retry_loop(tmp_path, monkeypatch):
    """ErrorDiagnosisAgent routes implementation_error directly back to SimulationParameterAgent."""
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "pipeline.json")

    clarifier_calls = 0
    param_calls = 0

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal clarifier_calls, param_calls
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the UAV Mission Manager"):
            clarifier_calls += 1
            reply = _sample_clarified_mission()
        elif sys_msg.startswith("You are the UAV Simulation Parameter Generator Agent"):
            param_calls += 1
            if param_calls == 1:
                bad_cfg = _passing_sim_config()
                del bad_cfg["sensor"]["fov_degrees"]  # triggers rejection in Simulation Executor
                reply = bad_cfg
            else:
                reply = _passing_sim_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            reply = {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": "Missing required parameter sensor.fov_degrees.",
                "root_causes": ["Missing sensor.fov_degrees"],
                "corrective_guidance": "Include sensor.fov_degrees in the configuration.",
            }
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {
                "overall_assessment": "PASS",
                "executive_summary": "Recovered and passed all simulation checks.",
                "clearance_analysis": "Clear of all obstacles.",
                "energy_analysis": "Sufficient battery reserve.",
                "coverage_analysis": "Coverage target met.",
                "flight_dynamics_insights": "Smooth B-spline flight.",
                "root_causes": [],
                "recommended_adjustments": [],
                "interpretable_report": "Simulation succeeded on attempt 2.",
            }
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}},
        )

    scenario = {"id": 99, "title": "Retry Code Builder", "prompt": "Patrol perimeter."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "out",
            save_visualization=False,
            max_iterations=3,
            client=client,
        )

    assert clarifier_calls == 1  # Not re-invoked on code_builder retry
    assert param_calls == 2
    assert result["total_iterations"] == 2
    assert result["iteration_history"][0]["diagnosis"]["route_to"] == "code_builder"
    assert result["stage_3_simulation_result"]["passed"] is True
    assert result["stage_4_mechanical_insight"]["overall_assessment"] == "PASS"
    assert result["pdf_report_path"] is not None
    assert (tmp_path / "out") in list(pipeline_main.Path(result["pdf_report_path"]).parents)


@pytest.mark.asyncio
async def test_pipeline_input_rewrite_retry_loop(tmp_path, monkeypatch):
    """ErrorDiagnosisAgent routes parameter_error to InputRewriteAgent -> InputClarifierAgent."""
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "pipeline.json")

    clarifier_calls = 0
    param_calls = 0
    rewrite_calls = 0

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal clarifier_calls, param_calls, rewrite_calls
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the UAV Mission Manager"):
            clarifier_calls += 1
            reply = _sample_clarified_mission()
        elif sys_msg.startswith("You are the UAV Simulation Parameter Generator Agent"):
            param_calls += 1
            reply = _nfz_failing_sim_config() if param_calls == 1 else _passing_sim_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            reply = {
                "error_category": "parameter_error",
                "route_to": "input_rewrite",
                "diagnosis_summary": "Route entered NFZ-Alpha.",
                "root_causes": ["NFZ_BREACH"],
                "corrective_guidance": "Route waypoints outside NFZ-Alpha.",
            }
        elif sys_msg.startswith("You are the Input Rewrite Agent"):
            rewrite_calls += 1
            reply = {
                "revised_prompt": "Patrol perimeter keeping clear of NFZ-Alpha.",
                "revision_summary": "Added NFZ-Alpha standoff constraint.",
                "adjusted_constraints": {"airspace_notes": "Avoid NFZ-Alpha"},
            }
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {
                "overall_assessment": "PASS",
                "executive_summary": "Revised route passed all feasibility checks.",
                "clearance_analysis": "Cleared NFZ-Alpha and buildings.",
                "energy_analysis": "Battery reserve intact.",
                "coverage_analysis": "Coverage target satisfied.",
                "flight_dynamics_insights": "Clean trajectory.",
                "root_causes": [],
                "recommended_adjustments": [],
                "interpretable_report": "After input rewrite, all mission checks passed.",
            }
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}},
        )

    scenario = {"id": 100, "title": "Retry Input Rewrite", "prompt": "Fly across center."}
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_pipeline(
            scenario=scenario,
            output_dir=tmp_path / "out",
            save_visualization=False,
            max_iterations=3,
            client=client,
        )

    assert clarifier_calls == 2  # Re-invoked after InputRewriteAgent
    assert param_calls == 2
    assert rewrite_calls == 1
    assert result["total_iterations"] == 2
    assert result["final_prompt"] == "Patrol perimeter keeping clear of NFZ-Alpha."
    assert result["iteration_history"][0]["diagnosis"]["route_to"] == "input_rewrite"
    assert result["stage_3_simulation_result"]["passed"] is True
    assert result["stage_4_mechanical_insight"]["overall_assessment"] == "PASS"


@pytest.mark.asyncio
async def test_pipeline_propagates_llm_model_to_all_agents(tmp_path, monkeypatch):
    """Verifies that a single model_name in main.py is passed to every agent created by run_pipeline."""
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "pipeline.json")
    observed_models = []

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        observed_models.append(body["model"])
        sys_msg = body["messages"][0]["content"]

        if sys_msg.startswith("You are the UAV Mission Manager"):
            reply = _sample_clarified_mission()
        elif sys_msg.startswith("You are the UAV Simulation Parameter Generator Agent"):
            reply = _nfz_failing_sim_config() if len(observed_models) <= 2 else _passing_sim_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            reply = {
                "error_category": "parameter_error",
                "route_to": "input_rewrite",
                "diagnosis_summary": "Route entered NFZ-Alpha.",
                "root_causes": ["NFZ_BREACH"],
                "corrective_guidance": "Avoid NFZ-Alpha.",
            }
        elif sys_msg.startswith("You are the Input Rewrite Agent"):
            reply = {
                "revised_prompt": "Patrol perimeter avoiding NFZ-Alpha.",
                "revision_summary": "Avoided NFZ-Alpha.",
                "adjusted_constraints": {},
            }
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    custom_model = "qwen2.5:14b"
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        result = await pipeline_main.run_pipeline(
            scenario={"id": 101, "title": "Model Propagation", "prompt": "Patrol perimeter."},
            output_dir=tmp_path / "out",
            save_visualization=False,
            model_name=custom_model,
            client=client,
        )

    assert result["model_name"] == custom_model
    assert len(observed_models) == 7
    assert all(m == custom_model for m in observed_models)


def test_get_environment_constraints_matches_sample_environment():
    from uav_sim.demo import get_environment_constraints

    constraints = get_environment_constraints()
    assert constraints["geofence"]["x_bounds_m"] == [20.0, 480.0]
    assert constraints["geofence"]["y_bounds_m"] == [20.0, 480.0]
    assert constraints["geofence"]["min_altitude_m"] == 20.0
    assert constraints["geofence"]["max_altitude_m"] == 100.0
    assert constraints["supported_trajectory_types"] == ["bspline", "dubins"]
    nfz_names = [n["name"] for n in constraints["no_fly_zones"]]
    assert any("NFZ-Alpha" in name for name in nfz_names)
    assert constraints["no_fly_zones"][0]["x_bounds_m"] == [180.0, 260.0]
    assert constraints["no_fly_zones"][0]["y_bounds_m"] == [260.0, 340.0]


@pytest.mark.asyncio
async def test_pipeline_passes_environment_constraints_to_input_and_recovery_agents(tmp_path, monkeypatch):
    """Verifies InputClarifierAgent, ErrorDiagnosisAgent, and InputRewriteAgent receive environment_constraints."""
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "pipeline.json")
    captured_user_prompts = {}
    param_calls = 0

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal param_calls
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        user_msg = body["messages"][-1]["content"]

        if sys_msg.startswith("You are the UAV Mission Manager"):
            captured_user_prompts.setdefault("clarifier", []).append((sys_msg, user_msg))
            reply = _sample_clarified_mission()
        elif sys_msg.startswith("You are the UAV Simulation Parameter Generator Agent"):
            param_calls += 1
            reply = _nfz_failing_sim_config() if param_calls == 1 else _passing_sim_config()
        elif sys_msg.startswith("You are the Error Diagnosis Agent"):
            captured_user_prompts.setdefault("diagnosis", []).append((sys_msg, user_msg))
            reply = {
                "error_category": "parameter_error",
                "route_to": "input_rewrite",
                "diagnosis_summary": "Route entered NFZ-Alpha.",
                "root_causes": ["NFZ_BREACH"],
                "corrective_guidance": "Route waypoints outside NFZ-Alpha.",
            }
        elif sys_msg.startswith("You are the Input Rewrite Agent"):
            captured_user_prompts.setdefault("rewrite", []).append((sys_msg, user_msg))
            reply = {
                "revised_prompt": "Patrol perimeter avoiding NFZ-Alpha.",
                "revision_summary": "Avoided NFZ-Alpha.",
                "adjusted_constraints": {},
            }
        elif sys_msg.startswith("You are the Mechanical Insight Agent"):
            reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
        else:
            raise AssertionError(f"Unexpected agent call: {sys_msg[:80]}")

        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        await pipeline_main.run_pipeline(
            scenario={"id": 102, "title": "Env Context Propagation", "prompt": "Fly at 400 ft AGL."},
            output_dir=tmp_path / "out",
            save_visualization=False,
            client=client,
        )

    for agent_key in ("clarifier", "diagnosis", "rewrite"):
        sys_msg, user_msg = captured_user_prompts[agent_key][0]
        assert "NFZ-Alpha" in sys_msg
        assert "[20.0, 100.0]" in sys_msg
        assert "environment_constraints" in user_msg
        assert "NFZ-Alpha" in user_msg
        assert "max_altitude_m" in user_msg


def test_mechanical_insight_agent_compile_pdf_report(tmp_path):
    """Verifies MechanicalInsightAgent.compile_pdf_report outputs a valid 2-page PDF."""
    agent = MechanicalInsightAgent(log_file=None)
    pipeline_data = {
        "scenario_id": 3,
        "title": "Theater-Scale Lawnmower Grid Survey",
        "model_name": "gemma4:26b",
        "raw_prompt": "Execute a wide-area parallel track raster survey across regional parcels.",
        "final_prompt": "Execute a wide-area lawnmower survey avoiding NFZ-Alpha.",
        "execution_time_s": 14.25,
        "total_iterations": 1,
        "iteration_history": [{"attempt": 1, "status": "PASS", "passed": True, "rejected": False}],
        "stage_1_clarified_mission": _sample_clarified_mission(),
        "stage_2_simulation_parameters": _passing_sim_config(),
        "stage_3_simulation_result": {
            "status": "PASS",
            "rejected": False,
            "passed": True,
            "trajectory_duration_s": 48.8,
            "total_samples": 1292,
            "visualization_path": None,
            "report_summary": (
                "1. SPATIAL CLEARANCE CHECK:\n   - Status                 : PASS\n"
                "   - Required Buffer        : 10.00 m\n   - Min Terrain Clearance  : 27.02 m\n"
                "   - Min Obstacle Clearance : 28.80 m\n   - Total Clearance Alerts : 0\n"
            ),
        },
        "stage_4_mechanical_insight": {
            "overall_assessment": "PASS",
            "executive_summary": "All spatial, energy, and coverage checks passed.",
            "clearance_analysis": "Maintained >27m terrain and obstacle clearance.",
            "energy_analysis": "Consumed 2.17 Wh; final SoC 97.1%.",
            "coverage_analysis": "Achieved 29.75% coverage exceeding minimum.",
            "flight_dynamics_insights": "Smooth B-spline trajectory.",
            "root_causes": [],
            "recommended_adjustments": ["Increase sweep density if higher coverage is desired."],
            "interpretable_report": "The UAV completed the corridor survey within all envelopes.",
        },
    }
    pdf_path = agent.compile_pdf_report(pipeline_data, output_dir=tmp_path / "MCP-SIM-Output")
    assert pdf_path.exists()
    assert pdf_path.suffix == ".pdf"
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert pdf_path.stat().st_size > 5000


@pytest.mark.parametrize("total_attempts", [5, 8])
def test_mechanical_insight_pdf_includes_final_pass_for_five_plus_iterations(tmp_path, total_attempts):
    """Verifies Page 2 Closed-Loop Execution Trace always includes Attempt 5+ / final PASS."""
    import pypdfium2 as pdfium

    agent = MechanicalInsightAgent(log_file=None)
    history = [
        {
            "attempt": idx,
            "status": "FAIL",
            "passed": False,
            "rejected": False,
            "diagnosis": {"diagnosis_summary": f"Attempt {idx} failed NFZ standoff check."},
            "rewrite": {"revision_summary": f"Attempt {idx} adjusted waypoints for NFZ clearance and coverage."},
        }
        for idx in range(1, total_attempts)
    ]
    history.append({"attempt": total_attempts, "status": "PASS", "passed": True, "rejected": False})

    pipeline_data = {
        "scenario_id": 2,
        "title": "Multi-Attempt ISR Recovery",
        "model_name": "gemma4:26b",
        "raw_prompt": "Fly persistent ISR perimeter avoiding NFZ-Alpha.",
        "execution_time_s": 120.5,
        "total_iterations": total_attempts,
        "iteration_history": history,
        "stage_1_clarified_mission": _sample_clarified_mission(),
        "stage_2_simulation_parameters": _passing_sim_config(),
        "stage_3_simulation_result": {
            "status": "PASS",
            "rejected": False,
            "passed": True,
            "trajectory_duration_s": 67.8,
            "total_samples": 2083,
            "visualization_path": None,
            "report_summary": "1. SPATIAL CLEARANCE CHECK:\n   - Status : PASS\n",
        },
        "stage_4_mechanical_insight": {"overall_assessment": "PASS", "executive_summary": "Passed."},
    }
    pdf_path = agent.compile_pdf_report(pipeline_data, output_dir=tmp_path / "MCP-SIM-Output")
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        assert len(doc) == 2
        page2_text = doc[1].get_textpage().get_text_range()
    finally:
        doc.close()
    assert "Attempt 1 [FAIL]" in page2_text
    assert f"Attempt {total_attempts} [PASS]" in page2_text
    if total_attempts == 5:
        assert "Attempt 4 [FAIL]" in page2_text
