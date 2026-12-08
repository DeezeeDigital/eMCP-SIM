import json
from pathlib import Path
import httpx
import pytest

from agents.base_agent import BaseAgent
from agents.mcp_sim.agent_input_clarifier import (
    InputClarifierAgent,
    UAVMissionManagerAgent,
    read_aircraft_specifications_file,
)


def test_read_aircraft_specifications_file():
    specs = read_aircraft_specifications_file()
    assert "RQ-11B Raven" in specs
    assert "Boeing Insitu ScanEagle" in specs
    assert "AAI RQ-7B Shadow" in specs


def test_read_aircraft_specifications_custom_file_dynamic(tmp_path):
    custom_spec = tmp_path / "custom_uavs.txt"
    custom_spec.write_text("GROUP 99: HyperDrone 5000", encoding="utf-8")

    specs = read_aircraft_specifications_file(custom_spec)
    assert "GROUP 99: HyperDrone 5000" in specs

    # Test dynamic file updates: editing the text file updates the agent immediately
    agent = InputClarifierAgent(spec_path=custom_spec)
    assert "HyperDrone 5000" in agent.get_aircraft_specifications()

    # Modify the text file
    custom_spec.write_text("GROUP 99: HyperDrone 6000 Updated", encoding="utf-8")
    assert "HyperDrone 6000 Updated" in agent.get_aircraft_specifications()


def test_missing_specifications_file_raises_error(tmp_path):
    missing_file = tmp_path / "non_existent.txt"
    with pytest.raises(FileNotFoundError):
        read_aircraft_specifications_file(missing_file)


def test_agent_inheritance_and_properties():
    agent = InputClarifierAgent()
    assert isinstance(agent, BaseAgent)
    assert agent.role_name == "UAV Mission Manager"
    assert "RQ-11B Raven" in agent.get_aircraft_specifications()
    assert UAVMissionManagerAgent is InputClarifierAgent


@pytest.mark.asyncio
async def test_clarify_mission_mocked(tmp_path):
    log_file = tmp_path / "mission_clarifier.log"
    received_requests = []

    mock_llm_response = {
        "selected_uav": {
            "group": "Group 1",
            "platform_name": "AeroVironment RQ-11B Raven",
            "selection_rationale": "Tight canyon requires 15m turning radius."
        },
        "operational_constraints": {
            "min_turning_radius_m": 15.0,
            "nominal_cruising_speed_mps": 18.0,
            "max_operating_wind_knots": 20.0,
            "max_endurance_hours": 1.5,
            "max_operational_range_km": 10.0,
            "energy_type": "LiPo Battery",
            "deployment_method": "Hand-launched"
        },
        "technical_mission_specification": {
            "mission_type": "Tactical SAR",
            "recommended_flight_pattern": "Linear Corridor Search",
            "target_operational_altitude_m": 120.0,
            "search_sector_radius_km": 3.0,
            "estimated_mission_duration_hours": 0.75,
            "required_payload": "Fixed EO/IR Camera (1.5 lbs)",
            "nfz_standoff_distance_m": 50.0,
            "wind_compensation_notes": "Maintain crab angle against 10 knot wind."
        },
        "clarified_technical_prompt": "Execute single-sortie tactical SAR in mountain gorge using RQ-11B Raven.",
        "key_success_factors": [
            "Keep turning radius below 20m.",
            "Complete sortie within 45 minutes."
        ]
    }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        received_requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(mock_llm_response)}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = InputClarifierAgent(client=client, log_file=log_file)
        result = await agent.clarify_mission(
            layman_input="Search for hikers in the gorge on foot.",
            environmental_context={"wind_knots": 10}
        )

    assert result["selected_uav"]["platform_name"] == "AeroVironment RQ-11B Raven"
    assert result["technical_mission_specification"]["mission_type"] == "Tactical SAR"
    assert len(received_requests) == 1
    assert "Search for hikers in the gorge on foot." in received_requests[0]["messages"][1]["content"]

    # Verify log output was saved
    assert log_file.exists()
    log_text = log_file.read_text(encoding="utf-8")
    assert "UAV Mission Manager" in log_text
    assert "Search for hikers in the gorge on foot." in log_text
    assert "AeroVironment RQ-11B Raven" in log_text


@pytest.mark.asyncio
async def test_select_best_matching_scenario():
    agent = InputClarifierAgent()
    candidates = [
        ({"scenario_id": 101, "title": "Gorge Recon"}, 0.92),
        ({"scenario_id": 102, "title": "Coastal Watch"}, 0.45)
    ]

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        reply = {
            "selected_scenario_id": 101,
            "selection_reasoning": "Gorge Recon closely matches canyon topography."
        }
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent._shared_client = client
        bench, reasoning = await agent.select_best_matching_scenario(
            current_prompt="Search gorge",
            current_scenario={"id": 1, "title": "Lost in canyon"},
            candidates=candidates
        )

    assert bench["scenario_id"] == 101
    assert "Gorge Recon" in reasoning
