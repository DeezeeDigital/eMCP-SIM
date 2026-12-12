import copy
import json
import httpx
import pytest

import main as pipeline_main
from agents.base_agent import BaseAgent
from agents.common.stage2_validator import (
    compute_violation_score,
    preflight_diagnose_config,
    repair_config_deterministically,
    sanitize_domain_fields,
)
from agents.emcp_sim.agent_path_generation import PathGenerationAgent
from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent
from agents.mcp_sim.agent_input_rewrite import InputRewriteAgent
from agents.mcp_sim.agent_parameter_generator import SimulationParameterAgent
from agents.mcp_sim.simulation_agent import UAVSimulationAgent
from tests.test_emcp_sim import (
    _airspace_reply,
    _mission_reply,
    _passing_path_config,
    _synthesis_reply,
    _vehicle_reply,
)


@pytest.mark.asyncio
async def test_base_agent_sends_low_temperature_options_and_supports_runtime_bump():
    captured_options = []

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_options.append(body.get("options"))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps({"ok": True})}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = BaseAgent("Tester", "System", client=client)
        await agent.generate_response("First call")
        agent.set_sampling_options(temperature=0.35, seed=45)
        await agent.generate_response("Retry call")

    assert captured_options[0]["temperature"] == pytest.approx(0.1)
    assert captured_options[0]["top_p"] == pytest.approx(0.9)
    assert "seed" not in captured_options[0]

    assert captured_options[1]["temperature"] == pytest.approx(0.35)
    assert captured_options[1]["seed"] == 45


def test_sanitize_domain_fields_fixes_out_of_domain_without_hiding_missing_keys():
    bad_cfg = {
        "buffer_distance": -5.0,
        "uav_spec": {"name": "Raven", "capacity_wh": 0.0, "power_consumption_watts": -10.0, "reserve_ratio": 1.2},
        "sensor": {"name": "BadCam", "fov_degrees": 360.0},
        "search_area": {"min_x": 50.0, "min_y": 50.0, "max_x": 450.0, "max_y": 450.0, "min_coverage_area": 10857344.0},
    }
    fixed = sanitize_domain_fields(
        copy.deepcopy(bad_cfg),
        mission_source={"technical_mission_specification": {"target_coverage_pct": 60.0}},
    )
    assert fixed["buffer_distance"] == 10.0
    assert fixed["uav_spec"]["capacity_wh"] > 0.0
    assert fixed["uav_spec"]["power_consumption_watts"] > 0.0
    assert 0.0 <= fixed["uav_spec"]["reserve_ratio"] < 1.0
    assert 10.0 <= fixed["sensor"]["fov_degrees"] <= 140.0
    # 160,000 box minus 6,400 NFZ-Alpha = 153,600 flyable -> 60% = 92,160
    assert fixed["search_area"]["min_coverage_area"] == pytest.approx(92160.0)

    # Missing fov_degrees must remain missing so validation rejections still trigger
    missing_fov = {"sensor": {"name": "NoFov"}}
    sanitize_domain_fields(missing_fov)
    assert "fov_degrees" not in missing_fov["sensor"]


@pytest.mark.asyncio
async def test_stage2_preflight_retry_works_symmetrically_for_mcp_and_emcp():
    bad_cfg = _passing_path_config()
    bad_cfg["waypoints"] = [
        {"x": 120.0, "y": 240.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
        {"x": 220.0, "y": 300.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
        {"x": 320.0, "y": 360.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
    ]
    good_cfg = _passing_path_config()

    for cls, method_name in (
        (SimulationParameterAgent, "generate_simulation_parameters"),
        (PathGenerationAgent, "generate_path"),
    ):
        calls = 0

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            reply = bad_cfg if calls == 1 else good_cfg
            return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
            agent = cls(client=client, log_file=None)
            cfg = await getattr(agent, method_name)(_synthesis_reply(), preflight_retries=1)

        assert calls == 2
        pre = preflight_diagnose_config(cfg)
        assert pre["passed"] is True


def test_repair_config_deterministically_fixes_nfz_geofence_and_coverage():
    broken_cfg = {
        "mission_name": "Broken Sweep",
        "trajectory_type": "dubins",
        "enforced_min_turn_radius_m": 45.0,
        "trajectory_params": {"min_turn_radius": 45.0},
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 30.0, "y": 30.0, "z": 35.0, "heading_deg": 0.0, "velocity": 25.0},
            {"x": 220.0, "y": 300.0, "z": 35.0, "heading_deg": 90.0, "velocity": 25.0},
            {"x": 470.0, "y": 470.0, "z": 35.0, "heading_deg": 180.0, "velocity": 25.0},
        ],
        "uav_spec": {"name": "ScanEagle", "capacity_wh": 20.0, "power_consumption_watts": 170.0, "reserve_ratio": 0.20},
        "sensor": {"name": "EO", "fov_degrees": 35.0},
        "search_area": {
            "min_x": 50.0,
            "min_y": 50.0,
            "max_x": 450.0,
            "max_y": 450.0,
            "min_coverage_area": 90000.0,
            "name": "Box",
        },
    }

    repaired, repairs = repair_config_deterministically(broken_cfg)
    assert repairs
    sim = UAVSimulationAgent(log_file=None).build_simulation_from_config(repaired)
    report = sim.run()
    assert report.passed is True


def test_error_diagnosis_guards_rejected_and_infeasible_coverage():
    agent = ErrorDiagnosisAgent(log_file=None)

    # Guard 1: Rejected config cannot be misrouted to input_rewrite
    diag_rej = agent._normalize_diagnosis(
        raw={"error_category": "parameter_error", "route_to": "input_rewrite", "diagnosis_summary": "Bad field"},
        error_context={"rejected": True, "error": "Missing sensor.fov_degrees"},
    )
    assert diag_rej["route_to"] == "code_builder"
    assert diag_rej["error_category"] == "implementation_error"

    # Guard 2: 100% NFZ-overlapping coverage target cannot loop forever on code_builder
    diag_cov = agent._normalize_diagnosis(
        raw={"error_category": "implementation_error", "route_to": "code_builder", "diagnosis_summary": "Coverage short"},
        error_context={"rejected": False, "passed": False},
        simulation_config={
            "search_area": {"min_x": 50.0, "min_y": 50.0, "max_x": 450.0, "max_y": 450.0, "min_coverage_area": 160000.0}
        },
    )
    assert diag_cov["route_to"] == "input_rewrite"
    assert diag_cov["error_category"] == "parameter_error"


@pytest.mark.asyncio
async def test_main_pipelines_preserve_history_across_rewrite_and_flag_stagnation(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_main, "DEFAULT_PIPELINE_LOG", tmp_path / "mcp.json")
    monkeypatch.setattr(pipeline_main, "DEFAULT_EMCP_PIPELINE_LOG", tmp_path / "emcp.json")

    duplicate_bad_cfg = _passing_path_config()
    duplicate_bad_cfg["waypoints"] = [
        {"x": 120.0, "y": 240.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
        {"x": 220.0, "y": 300.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
        {"x": 320.0, "y": 360.0, "z": 60.0, "heading_deg": 45.0, "velocity": 18.0},
    ]

    for arch in ("mcp_sim", "emcp_sim"):
        stage2_prompts = []
        rewrite_prompts = []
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
                    "technical_mission_specification": {"mission_type": "SAR", "recommended_flight_pattern": "Grid"},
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
                stage2_prompts.append(user_msg)
                stage2_calls += 1
                # Attempt 1: bad -> input_rewrite
                # Attempt 2: same bad -> code_builder (triggers STAGNATION WARNING for attempt 3)
                # Attempt 3: passing
                reply = duplicate_bad_cfg if stage2_calls in (1, 2) else _passing_path_config()
            elif sys_msg.startswith("You are the Error Diagnosis Agent"):
                if stage2_calls == 1:
                    reply = {
                        "error_category": "parameter_error",
                        "route_to": "input_rewrite",
                        "diagnosis_summary": "Entered NFZ-Alpha.",
                        "root_causes": ["NFZ_BREACH"],
                        "corrective_guidance": "Detour around NFZ-Alpha.",
                    }
                else:
                    reply = {
                        "error_category": "implementation_error",
                        "route_to": "code_builder",
                        "diagnosis_summary": "Repeated NFZ-Alpha crossing.",
                        "root_causes": ["CHORD CROSSING"],
                        "corrective_guidance": "Move waypoints.",
                    }
            elif sys_msg.startswith("You are the Input Rewrite Agent"):
                rewrite_prompts.append(user_msg)
                reply = {"revised_prompt": "Fly SAR avoiding NFZ-Alpha.", "revision_summary": "Detoured."}
            elif sys_msg.startswith("You are the Mechanical Insight Agent"):
                reply = {"overall_assessment": "PASS", "executive_summary": "Passed."}
            else:
                raise AssertionError(f"Unexpected call ({arch}): {sys_msg[:80]}")

            return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(reply)}})

        scenario = {"id": 55, "title": "Memory & Stagnation Check", "prompt": "Original 60% SAR mission."}
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
            res = await pipeline_main.run_pipeline(
                scenario=scenario,
                output_dir=tmp_path / f"out_{arch}",
                save_visualization=False,
                save_pdf=False,
                max_iterations=4,
                client=client,
                pipeline=arch,
            )

        assert res["total_iterations"] == 3
        assert res["stage_3_simulation_result"]["passed"] is True
        # Original prompt anchored in InputRewriteAgent
        assert "immutable_original_prompt" in rewrite_prompts[0]
        assert "Original 60% SAR mission." in rewrite_prompts[0]
        # Failure history survived input_rewrite into Attempt 2
        assert "PRIOR FAILED ATTEMPTS FOR THIS MISSION" in stage2_prompts[1]
        assert '"attempt": 1' in stage2_prompts[1]
        assert '"violation_score"' in stage2_prompts[1]
        # Stagnation warning injected into Attempt 3 after Attempt 2 duplicated Attempt 1
        assert "STAGNATION WARNING" in stage2_prompts[2]
