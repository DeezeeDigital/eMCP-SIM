import copy
import json
import httpx
import pytest

from agents.base_agent import BaseAgent
from agents.simulation_agent import UAVSimulationAgent as ProxyUAVSimulationAgent
from agents.mcp_sim.simulation_agent import UAVSimulationAgent
from uav_sim.models import Waypoint, UAVSpecification
from uav_sim.simulation import UAVSimulation
from uav_sim.checker import FeasibilityReport


def _valid_config() -> dict:
    return {
        "mission_name": "Test Patrol",
        "trajectory_type": "bspline",
        "buffer_distance": 12.0,
        "waypoints": [
            {"x": 50.0, "y": 50.0, "z": 60.0, "heading_deg": 45.0, "velocity": 15.0},
            {"x": 100.0, "y": 100.0, "z": 60.0, "heading_deg": 45.0, "velocity": 15.0},
            {"x": 150.0, "y": 150.0, "z": 60.0, "heading_deg": 45.0, "velocity": 15.0},
        ],
        "uav_spec": {
            "name": "TestDrone",
            "capacity_wh": 50.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20,
        },
        "sensor": {
            "name": "TestCam",
            "fov_degrees": 65.0,
        },
        "search_area": {
            "min_x": 40.0,
            "min_y": 40.0,
            "max_x": 160.0,
            "max_y": 160.0,
            "min_coverage_area": 5000.0,
            "name": "Target Area",
        },
    }


def test_simulation_agent_inheritance():
    agent = UAVSimulationAgent()
    assert isinstance(agent, BaseAgent)
    assert ProxyUAVSimulationAgent is UAVSimulationAgent
    assert agent.role_name == "UAV Simulation Agent"
    assert agent.model_name == "gemma4:26b"


def test_build_simulation_from_config():
    agent = UAVSimulationAgent()
    config = _valid_config()

    sim = agent.build_simulation_from_config(config)
    assert isinstance(sim, UAVSimulation)
    assert len(sim.waypoints) == 3
    assert sim.buffer_distance == 12.0
    assert sim.uav_spec.name == "TestDrone"
    assert sim.sensor.fov_degrees == 65.0
    assert sim.search_area.name == "Target Area"


@pytest.mark.parametrize(
    "mutator, expected_missing",
    [
        (lambda c: c.pop("mission_name"), "mission_name"),
        (lambda c: c.pop("trajectory_type"), "trajectory_type"),
        (lambda c: c.pop("buffer_distance"), "buffer_distance"),
        (lambda c: c.pop("waypoints"), "waypoints"),
        (lambda c: c["waypoints"][0].pop("heading_deg"), "waypoints[0].heading_deg"),
        (lambda c: c["waypoints"][1].pop("velocity"), "waypoints[1].velocity"),
        (lambda c: c.pop("uav_spec"), "uav_spec"),
        (lambda c: c["uav_spec"].pop("reserve_ratio"), "uav_spec.reserve_ratio"),
        (lambda c: c.pop("sensor"), "sensor"),
        (lambda c: c["sensor"].pop("fov_degrees"), "sensor.fov_degrees"),
        (lambda c: c.pop("search_area"), "search_area"),
        (lambda c: c["search_area"].pop("min_coverage_area"), "search_area.min_coverage_area"),
    ],
)
def test_build_simulation_from_config_rejects_missing_parameters(mutator, expected_missing):
    agent = UAVSimulationAgent()
    config = copy.deepcopy(_valid_config())
    mutator(config)

    with pytest.raises(ValueError, match=expected_missing.replace("[", r"\[").replace("]", r"\]")):
        agent.build_simulation_from_config(config)


def test_execute_simulation():
    agent = UAVSimulationAgent()
    waypoints = [
        Waypoint.from_degrees(x=50.0, y=50.0, z=60.0, heading_deg=45.0, velocity=15.0),
        Waypoint.from_degrees(x=100.0, y=100.0, z=60.0, heading_deg=45.0, velocity=15.0),
    ]
    uav_spec = UAVSpecification.from_watt_hours(capacity_wh=50.0, power_consumption_watts=150.0)
    sim = UAVSimulation(waypoints=waypoints, uav_spec=uav_spec)

    report, chart_path = agent.execute_simulation(sim)
    assert isinstance(report, FeasibilityReport)
    assert chart_path is None
    assert report.total_samples > 0


@pytest.mark.asyncio
async def test_bspline_prevents_geofence_overshoot_on_sparse_lawnmower_waypoints():
    """Verifies sparse 300m lawnmower legs do not overshoot the [20, 480] geofence."""
    agent = UAVSimulationAgent(log_file=None)
    config = {
        "mission_name": "Wide-Area Pipeline Inspection Grid Sweep",
        "trajectory_type": "bspline",
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 100.0, "y": 120.0, "z": 65.0, "heading_deg": 90.0, "velocity": 45.0},
            {"x": 250.0, "y": 120.0, "z": 65.0, "heading_deg": 90.0, "velocity": 45.0},
            {"x": 400.0, "y": 120.0, "z": 65.0, "heading_deg": 90.0, "velocity": 45.0},
            {"x": 400.0, "y": 230.0, "z": 65.0, "heading_deg": 0.0, "velocity": 45.0},
            {"x": 250.0, "y": 230.0, "z": 65.0, "heading_deg": 270.0, "velocity": 45.0},
            {"x": 100.0, "y": 230.0, "z": 65.0, "heading_deg": 270.0, "velocity": 45.0},
            {"x": 100.0, "y": 380.0, "z": 65.0, "heading_deg": 0.0, "velocity": 45.0},
            {"x": 400.0, "y": 380.0, "z": 65.0, "heading_deg": 90.0, "velocity": 45.0},
        ],
        "uav_spec": {
            "name": "AAI RQ-7B Shadow",
            "capacity_wh": 400.0,
            "power_consumption_watts": 300.0,
            "reserve_ratio": 0.2,
        },
        "sensor": {
            "name": "High-density multi-sensor inspection suite (EO/IR/SAR)",
            "fov_degrees": 72.0,
        },
        "search_area": {
            "min_x": 100.0,
            "min_y": 100.0,
            "max_x": 400.0,
            "max_y": 400.0,
            "min_coverage_area": 36000.0,
            "name": "Pipeline Inspection Sector",
        },
    }

    result = await agent.run_mission_from_config(
        config=config,
        save_visualization=False,
        evaluate_with_llm=False,
    )
    assert result["status"] == "PASS"
    assert result["passed"] is True
    assert "Geofence Breaches      : 0" in result["report_summary"]


@pytest.mark.asyncio
async def test_run_mission_from_config_rejects_incomplete_config():
    llm_called = False

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_called
        llm_called = True
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "{}"}})

    incomplete = copy.deepcopy(_valid_config())
    del incomplete["sensor"]
    del incomplete["search_area"]["min_coverage_area"]
    del incomplete["waypoints"][0]["velocity"]

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = UAVSimulationAgent(client=client, log_file=None)
        result = await agent.run_mission_from_config(
            config=incomplete,
            mission_input="Test incomplete config",
            save_visualization=False,
        )

    assert result["status"] == "REJECTED"
    assert result["rejected"] is True
    assert result["passed"] is False
    assert "sensor" in result["missing_parameters"]
    assert "search_area.min_coverage_area" in result["missing_parameters"]
    assert "waypoints[0].velocity" in result["missing_parameters"]
    assert result["analysis"]["overall_assessment"] == "REJECTED"
    assert llm_called is False


@pytest.mark.asyncio
async def test_run_mission_from_config_rejects_invalid_domain_value():
    agent = UAVSimulationAgent(log_file=None)
    bad_config = copy.deepcopy(_valid_config())
    bad_config["trajectory_type"] = "spiral"

    result = await agent.run_mission_from_config(
        config=bad_config,
        save_visualization=False,
    )

    assert result["status"] == "REJECTED"
    assert result["rejected"] is True
    assert result["passed"] is False
    assert "Unsupported trajectory type" in result["error"]


@pytest.mark.asyncio
async def test_run_mission_rejects_when_llm_omits_parameters():
    incomplete_plan = {
        "mission_name": "Incomplete Patrol",
        "waypoints": [
            {"x": 50.0, "y": 50.0, "z": 60.0},
        ],
    }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(incomplete_plan)}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = UAVSimulationAgent(client=client, log_file=None)
        result = await agent.run_mission(
            mission_input="Fly patrol",
            save_visualization=False,
        )

    assert result["status"] == "REJECTED"
    assert result["rejected"] is True
    assert result["passed"] is False
    assert "trajectory_type" in result["missing_parameters"]
    assert "buffer_distance" in result["missing_parameters"]
    assert "uav_spec" in result["missing_parameters"]
    assert "sensor" in result["missing_parameters"]
    assert "search_area" in result["missing_parameters"]
    assert "waypoints[0].heading_deg" in result["missing_parameters"]
    assert "waypoints[0].velocity" in result["missing_parameters"]
    assert any("at least 2 waypoints" in err for err in result["validation_errors"])


@pytest.mark.asyncio
async def test_run_mission_mocked(tmp_path):
    log_file = tmp_path / "sim_agent.log"
    out_dir = tmp_path / "sim_output"

    mock_plan = {
        "mission_name": "Perimeter Patrol",
        "trajectory_type": "bspline",
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 50.0, "y": 50.0, "z": 60.0, "heading_deg": 45.0, "velocity": 15.0},
            {"x": 150.0, "y": 100.0, "z": 60.0, "heading_deg": 30.0, "velocity": 15.0},
            {"x": 250.0, "y": 150.0, "z": 60.0, "heading_deg": 30.0, "velocity": 15.0},
        ],
        "uav_spec": {
            "name": "Surveyor-600",
            "capacity_wh": 60.0,
            "power_consumption_watts": 180.0,
            "reserve_ratio": 0.20,
        },
        "sensor": {
            "name": "SurveyCam",
            "fov_degrees": 70.0,
        },
        "search_area": {
            "min_x": 40.0,
            "min_y": 40.0,
            "max_x": 260.0,
            "max_y": 160.0,
            "min_coverage_area": 5000.0,
            "name": "Patrol Area",
        },
    }

    mock_analysis = {
        "overall_assessment": "PASS",
        "executive_summary": "Flight cleared all obstacles and maintained sufficient battery reserves.",
        "clearance_analysis": "Maintained > 10m buffer above all structures.",
        "energy_analysis": "Consumed 4.2 Wh, final SoC at 93%.",
        "coverage_analysis": "Coverage target satisfied.",
        "root_causes": [],
        "recommended_adjustments": [],
    }

    call_count = 0

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        data = json.loads(request.content)
        user_msg = data["messages"][-1]["content"]

        if "Translate the following UAV mission input" in user_msg:
            reply = mock_plan
        else:
            reply = mock_analysis

        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(reply)}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = UAVSimulationAgent(client=client, log_file=log_file)
        result = await agent.run_mission(
            mission_input="Fly perimeter patrol at 60m altitude.",
            output_dir=out_dir,
            save_visualization=True,
        )

    assert result["status"] == "PASS"
    assert result["rejected"] is False
    assert result["mission_name"] == "Perimeter Patrol"
    assert result["passed"] is True
    assert result["analysis"]["overall_assessment"] == "PASS"
    assert log_file.exists()
    assert (out_dir).exists()
    assert result["visualization_path"] is not None


@pytest.mark.asyncio
async def test_feasibility_report_exposes_per_domain_telemetry_and_segment_attribution():
    from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent
    from agents.mcp_sim.report_pdf import _parse_report_summary

    agent = UAVSimulationAgent(log_file=None)
    # Intentionally triggers clearance (NFZ-Alpha), geofence (X > 480), and coverage failure simultaneously
    failing_config = {
        "mission_name": "Multi-Domain Failure Telemetry Check",
        "trajectory_type": "bspline",
        "buffer_distance": 10.0,
        "waypoints": [
            {"x": 150.0, "y": 280.0, "z": 60.0, "heading_deg": 0.0, "velocity": 18.0},
            {"x": 220.0, "y": 300.0, "z": 60.0, "heading_deg": 0.0, "velocity": 18.0},
            {"x": 495.0, "y": 300.0, "z": 60.0, "heading_deg": 0.0, "velocity": 18.0},
        ],
        "uav_spec": {
            "name": "TestDrone",
            "capacity_wh": 75.0,
            "power_consumption_watts": 150.0,
            "reserve_ratio": 0.20,
        },
        "sensor": {"name": "NarrowCam", "fov_degrees": 45.0},
        "search_area": {
            "min_x": 100.0,
            "min_y": 100.0,
            "max_x": 400.0,
            "max_y": 400.0,
            "min_coverage_area": 60000.0,
            "name": "Overlap Box",
        },
    }

    result = await agent.run_mission_from_config(
        config=failing_config,
        save_visualization=False,
        evaluate_with_llm=False,
    )
    assert result["passed"] is False

    telemetry = result["simulation_telemetry"]
    assert telemetry["trajectory_bounds_m"]["x"][1] > 480.0
    assert "NFZ-Alpha (Sensitive Facility)" in telemetry["clearance"]["per_obstacle_min_distances"]
    assert telemetry["geofence"]["worst_breach"] is not None
    assert any("X=" in ax for ax in telemetry["geofence"]["worst_breach"]["breached_axes"])
    assert telemetry["coverage"]["uncovered_bounds_m"] is not None
    assert telemetry["coverage"]["sensor_swath_width_m"]["mean"] > 0.0
    assert telemetry["coverage"]["search_area_nfz_overlap_m2"] == pytest.approx(6400.0, rel=1e-3)

    summary = result["report_summary"]
    assert "PER-DOMAIN VIOLATION HIGHLIGHTS:" in summary
    assert "[Clearance -" in summary
    assert "[Geofence" in summary
    assert "[Coverage]" in summary

    # Ensure PDF summary table regex parser remains 100% compatible
    parsed_rows = _parse_report_summary(summary)
    assert [row[0] for row in parsed_rows] == [
        "Spatial Clearance",
        "Geofence Adherence",
        "Propulsion & Battery",
        "Optical Sensor Coverage",
    ]

    diag_notes = ErrorDiagnosisAgent._inspect_geometry_diagnostics(
        failing_config,
        simulation_telemetry=telemetry,
    )
    joined = "\n".join(diag_notes)
    assert "Worst geofence breach" in joined and "WP " in joined
    assert "Worst clearance violation vs 'NFZ-Alpha" in joined
    assert "Coverage shortfall telemetry:" in joined


def test_get_environment_constraints_includes_physics_metadata():
    from uav_sim.demo import get_environment_constraints

    constraints = get_environment_constraints()
    assert "mean" in constraints["terrain_elevation_m"]
    assert "heading_deg" in constraints["coordinate_and_heading_conventions"]
    assert "dubins" in constraints["trajectory_kinematics"]
    assert "bspline" in constraints["trajectory_kinematics"]
    assert "W = 2" in constraints["optical_sensor_physics"]["swath_width_formula"]
    assert "clearance_and_energy_criteria" in constraints
    assert "recommended_waypoint_safe_box_m" not in constraints


def test_error_diagnosis_distinguishes_chord_crossing_from_curved_arc_overshoot():
    from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent

    telemetry_nfz = {
        "clearance": {
            "passed": False,
            "required_buffer_m": 10.0,
            "worst_violations_by_obstacle": {
                "NFZ-Alpha (Sensitive Facility)": {
                    "t": 30.7,
                    "position": [224.4, 339.6, 80.0],
                    "actual_distance": 0.0,
                    "required_distance": 10.0,
                }
            },
        }
    }

    # Case A: Straight chord (250, 350) -> (250, 250) slices straight through NFZ-Alpha [180,260]x[260,340]
    chord_crossing_cfg = {
        "trajectory_type": "dubins",
        "buffer_distance": 10.0,
        "trajectory_params": {"min_turn_radius": 15.0},
        "waypoints": [
            {"x": 250.0, "y": 250.0, "z": 80.0, "heading_deg": 180.0},
            {"x": 150.0, "y": 250.0, "z": 80.0, "heading_deg": 180.0},
            {"x": 350.0, "y": 250.0, "z": 80.0, "heading_deg": 0.0},
            {"x": 250.0, "y": 350.0, "z": 80.0, "heading_deg": 135.0},
            {"x": 250.0, "y": 250.0, "z": 80.0, "heading_deg": -90.0},
        ],
    }
    notes_chord = ErrorDiagnosisAgent._inspect_geometry_diagnostics(
        chord_crossing_cfg,
        simulation_telemetry=telemetry_nfz,
    )
    joined_chord = "\n".join(notes_chord)
    assert "CHORD CROSSING:" in joined_chord
    assert "WP 3->4" in joined_chord
    assert "CANNOT fix a crossing chord" in joined_chord

    # Case B: Straight chords all clear NFZ-Alpha + 10m ([170,270]x[250,350]), so breach is arc overshoot
    arc_overshoot_cfg = {
        "trajectory_type": "dubins",
        "buffer_distance": 10.0,
        "trajectory_params": {"min_turn_radius": 25.0},
        "waypoints": [
            {"x": 160.0, "y": 240.0, "z": 80.0, "heading_deg": 90.0},
            {"x": 160.0, "y": 360.0, "z": 80.0, "heading_deg": 0.0},
            {"x": 280.0, "y": 360.0, "z": 80.0, "heading_deg": -90.0},
        ],
    }
    notes_arc = ErrorDiagnosisAgent._inspect_geometry_diagnostics(
        arc_overshoot_cfg,
        simulation_telemetry=telemetry_nfz,
    )
    joined_arc = "\n".join(notes_arc)
    assert "CURVED ARC OVERSHOOT:" in joined_arc
    assert "CHORD CROSSING:" not in joined_arc


def test_error_diagnosis_flags_unscaled_coverage_area():
    from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent

    unscaled_cfg = {
        "trajectory_type": "dubins",
        "search_area": {
            "min_x": 50.0,
            "max_x": 400.0,
            "min_y": 50.0,
            "max_y": 400.0,
            "min_coverage_area": 10857344.0,
        },
        "waypoints": [
            {"x": 80.0, "y": 80.0, "z": 60.0},
            {"x": 160.0, "y": 80.0, "z": 60.0},
        ],
    }
    notes_unscaled = ErrorDiagnosisAgent._inspect_geometry_diagnostics(unscaled_cfg)
    joined_unscaled = "\n".join(notes_unscaled)
    assert "UNSCALED COVERAGE AREA:" in joined_unscaled
    assert "10,857,344.0 m^2" in joined_unscaled
    assert "122,500.0 m^2" in joined_unscaled

    scaled_cfg = {
        "trajectory_type": "dubins",
        "search_area": {
            "min_x": 50.0,
            "max_x": 450.0,
            "min_y": 50.0,
            "max_y": 450.0,
            "min_coverage_area": 92160.0,
        },
        "waypoints": [
            {"x": 80.0, "y": 80.0, "z": 60.0},
            {"x": 160.0, "y": 80.0, "z": 60.0},
        ],
    }
    notes_scaled = ErrorDiagnosisAgent._inspect_geometry_diagnostics(scaled_cfg)
    assert "UNSCALED COVERAGE AREA:" not in "\n".join(notes_scaled)


def test_error_diagnosis_tower_z_hint_and_sparse_coverage_notes():
    from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent

    cfg = {
        "trajectory_type": "bspline",
        "buffer_distance": 10.0,
        "sensor": {"name": "OpticalSensor", "fov_degrees": 70.0},
        "search_area": {"min_x": 40.0, "max_x": 460.0, "min_y": 40.0, "max_y": 460.0, "min_coverage_area": 100000.0},
        "waypoints": [
            {"x": 60.0, "y": 150.0, "z": 50.0, "heading_deg": 0.0},
            {"x": 440.0, "y": 150.0, "z": 50.0, "heading_deg": 0.0},
            {"x": 440.0, "y": 400.0, "z": 50.0, "heading_deg": 90.0},
            {"x": 60.0, "y": 400.0, "z": 50.0, "heading_deg": 180.0},
        ],
    }
    telem = {
        "clearance": {
            "passed": False,
            "required_buffer_m": 10.0,
            "worst_violations_by_obstacle": {
                "Communication Tower": {
                    "t": 12.0,
                    "position": [150.0, 150.0, 50.0],
                    "actual_distance": 5.0,
                    "required_distance": 10.0,
                }
            },
        },
        "coverage": {
            "passed": False,
            "search_area_covered_m2": 48000.0,
            "min_coverage_area_required_m2": 100000.0,
            "coverage_percentage": 28.2,
            "min_passing_percentage": 58.8,
            "sensor_swath_width_m": {"mean": 41.4},
            "mean_agl_m": 29.6,
            "uncovered_bounds_m": [60.0, 60.0, 440.0, 440.0],
        },
    }
    notes = "\n".join(ErrorDiagnosisAgent._inspect_geometry_diagnostics(cfg, simulation_telemetry=telem))
    assert "Z:[0,45]m — either raise flight altitude" in notes
    assert "SPARSE WAYPOINTS COVERAGE DEFICIT:" in notes
    assert "NARROW SWATH ALTITUDE/FOV:" in notes
