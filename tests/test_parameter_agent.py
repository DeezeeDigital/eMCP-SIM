import copy
import json
from pathlib import Path
import httpx
import pytest

from agents.base_agent import BaseAgent
from agents.mcp_sim.agent_parameter_generator import SimulationParameterAgent
from agents.mcp_sim.simulation_agent import UAVSimulationAgent
from agents.mcp_sim.agent_input_clarifier import InputClarifierAgent
from main import load_sample_inputs


def test_parameter_agent_inheritance():
    agent = SimulationParameterAgent()
    assert isinstance(agent, BaseAgent)
    assert agent.role_name == "Simulation Parameter Agent"


def test_load_sample_inputs():
    inputs = load_sample_inputs()
    assert len(inputs) == 35
    assert inputs[0]["id"] == 1
    assert "prompt" in inputs[0]


def test_sanitize_config_clamping():
    agent = SimulationParameterAgent()
    raw_config = {
        "mission_name": "Test Boundary Check",
        "waypoints": [
            {"x": -100.0, "y": 600.0, "z": 10.0, "heading_deg": 45.0, "velocity": 5.0},
            {"x": 200.0, "y": 200.0, "z": 150.0, "heading_deg": 45.0, "velocity": 80.0},
        ]
    }
    clarified = {
        "selected_uav": {"platform_name": "Test Drone"}
    }
    sanitized = agent._sanitize_config(raw_config, clarified)

    wps = sanitized["waypoints"]
    assert len(wps) == 2
    # Clamped inside geofence
    assert wps[0]["x"] == 30.0
    assert wps[0]["y"] == 470.0
    assert wps[0]["z"] == 35.0
    assert wps[0]["velocity"] == 10.0

    assert wps[1]["z"] == 95.0
    assert wps[1]["velocity"] == 50.0

    # Ensured UAV spec, sensor, search area
    assert "uav_spec" in sanitized
    assert "sensor" in sanitized
    assert "search_area" in sanitized


def test_sanitize_config_restricts_trajectory_type_to_bspline_or_dubins():
    agent = SimulationParameterAgent()
    clarified = {"selected_uav": {"platform_name": "Test Drone"}}

    linear_cfg = agent._sanitize_config({"trajectory_type": "linear"}, clarified)
    assert linear_cfg["trajectory_type"] == "bspline"

    invalid_type_cfg = agent._sanitize_config({"trajectory_type": None}, clarified)
    assert invalid_type_cfg["trajectory_type"] == "bspline"

    dubins_cfg = agent._sanitize_config({"trajectory_type": "DUBINS"}, clarified)
    assert dubins_cfg["trajectory_type"] == "dubins"

    bspline_cfg = agent._sanitize_config({"trajectory_type": "bspline"}, clarified)
    assert bspline_cfg["trajectory_type"] == "bspline"


def test_sanitize_config_aligns_mismatched_bspline_endpoint_headings():
    agent = SimulationParameterAgent()
    clarified = {"selected_uav": {"platform_name": "AAI RQ-7B Shadow"}}
    raw_config = {
        "trajectory_type": "bspline",
        "waypoints": [
            {"x": 100.0, "y": 120.0, "z": 65.0, "heading_deg": 90.0, "velocity": 45.0},
            {"x": 250.0, "y": 120.0, "z": 65.0, "heading_deg": 0.0, "velocity": 45.0},
            {"x": 100.0, "y": 380.0, "z": 65.0, "heading_deg": 0.0, "velocity": 45.0},
            {"x": 400.0, "y": 380.0, "z": 65.0, "heading_deg": 90.0, "velocity": 45.0},
        ],
    }

    sanitized = agent._sanitize_config(copy.deepcopy(raw_config), clarified)
    assert len(sanitized["waypoints"]) == 4
    assert sanitized["waypoints"][0]["heading_deg"] == pytest.approx(0.0)
    assert sanitized["waypoints"][-1]["heading_deg"] == pytest.approx(0.0)

    # Dubins endpoint headings should be preserved as-is
    dubins_input = copy.deepcopy(raw_config)
    dubins_input["trajectory_type"] = "dubins"
    dubins_sanitized = agent._sanitize_config(dubins_input, clarified)
    assert dubins_sanitized["waypoints"][0]["heading_deg"] == 90.0
    assert dubins_sanitized["waypoints"][-1]["heading_deg"] == 90.0


@pytest.mark.asyncio
async def test_generate_simulation_parameters_mocked(tmp_path):
    log_file = tmp_path / "param_agent.log"
    mock_params = {
        "mission_name": "Corridor Survey",
        "trajectory_type": "bspline",
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 60.0, "y": 60.0, "z": 55.0, "heading_deg": 45.0, "velocity": 16.0},
            {"x": 120.0, "y": 180.0, "z": 60.0, "heading_deg": 60.0, "velocity": 16.0},
            {"x": 350.0, "y": 120.0, "z": 60.0, "heading_deg": -30.0, "velocity": 16.0},
        ],
        "uav_spec": {
            "name": "AeroVironment RQ-11B Raven",
            "capacity_wh": 75.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20
        },
        "sensor": {
            "name": "SurveyCam",
            "fov_degrees": 70.0
        },
        "search_area": {
            "min_x": 50.0,
            "min_y": 50.0,
            "max_x": 400.0,
            "max_y": 400.0,
            "min_coverage_area": 25000.0,
            "name": "Corridor Target"
        }
    }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(mock_params)}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = SimulationParameterAgent(client=client, log_file=log_file)
        clarified = {
            "selected_uav": {"platform_name": "AeroVironment RQ-11B Raven"},
            "technical_mission_specification": {"recommended_flight_pattern": "Sector Search"}
        }
        params = await agent.generate_simulation_parameters(clarified)

    assert params["mission_name"] == "Corridor Survey"
    assert len(params["waypoints"]) == 3
    assert params["uav_spec"]["name"] == "AeroVironment RQ-11B Raven"
    assert log_file.exists()


@pytest.mark.asyncio
async def test_full_pipeline_mocked(tmp_path):
    """Verifies that Clarifier -> Parameter Agent -> Simulation Agent chain connects correctly."""
    out_dir = tmp_path / "sim_output"

    stage1_response = {
        "selected_uav": {
            "group": "Group 1",
            "platform_name": "AeroVironment RQ-11B Raven",
            "selection_rationale": "Lightweight hand-launch suitable for terrain."
        },
        "operational_constraints": {
            "min_turning_radius_m": 20.0,
            "nominal_cruising_speed_mps": 18.0,
            "max_operating_wind_knots": 20.0,
            "max_endurance_hours": 1.5,
            "max_operational_range_km": 10.0,
            "energy_type": "LiPo",
            "deployment_method": "Hand-launched"
        },
        "technical_mission_specification": {
            "mission_type": "Tactical SAR",
            "recommended_flight_pattern": "Linear Corridor Search",
            "target_operational_altitude_m": 55.0,
            "search_sector_radius_km": 2.0,
            "estimated_mission_duration_hours": 0.5,
            "required_payload": "Fixed EO/IR Camera",
            "nfz_standoff_distance_m": 10.0,
            "wind_compensation_notes": "None"
        },
        "clarified_technical_prompt": "Fly corridor search with Raven.",
        "key_success_factors": ["Stay clear of NFZ"]
    }

    # 6-waypoint feasible route from demo.py (Scenario A)
    stage2_response = {
        "mission_name": "Tactical SAR Pipeline Run",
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
            "reserve_ratio": 0.20
        },
        "sensor": {
            "name": "EO-Sensor",
            "fov_degrees": 70.0
        },
        "search_area": {
            "min_x": 50.0,
            "min_y": 50.0,
            "max_x": 450.0,
            "max_y": 450.0,
            "min_coverage_area": 10000.0,
            "name": "Pipeline Search Area"
        }
    }

    stage3_analysis = {
        "overall_assessment": "PASS",
        "executive_summary": "Flight cleared obstacles and completed survey.",
        "clearance_analysis": "Cleared all buildings and NFZ.",
        "energy_analysis": "Energy reserves intact.",
        "coverage_analysis": "Coverage satisfied.",
        "root_causes": [],
        "recommended_adjustments": []
    }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        content = data["messages"][-1]["content"]

        if "Cross-reference the attached Official Aircraft Specifications Document" in content:
            reply = stage1_response
        elif "generate concrete, quantified simulation parameters" in content:
            reply = stage2_response
        else:
            reply = stage3_analysis

        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        clarifier = InputClarifierAgent(client=client, log_file=None)
        param_agent = SimulationParameterAgent(client=client, log_file=None)
        sim_agent = UAVSimulationAgent(client=client, log_file=None)

        # Stage 1: Clarifier
        clarified = await clarifier.clarify_mission("Search canyon for missing hikers.")
        assert clarified["selected_uav"]["platform_name"] == "AeroVironment RQ-11B Raven"

        # Stage 2: Parameter Generator
        sim_config = await param_agent.generate_simulation_parameters(clarified)
        assert len(sim_config["waypoints"]) == 6

        # Stage 3: Simulator
        sim_result = await sim_agent.run_mission_from_config(
            config=sim_config,
            mission_input="Search canyon for missing hikers.",
            output_dir=out_dir,
            save_visualization=True
        )
        assert sim_result["mission_name"] == "Tactical SAR Pipeline Run"
        assert sim_result["passed"] is True
        assert sim_result["analysis"]["overall_assessment"] == "PASS"
        assert (out_dir).exists()
