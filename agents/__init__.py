from .base_agent import BaseAgent, clean_json_string

__all__ = [
    "BaseAgent",
    "clean_json_string",
    "TestAgent",
    "UAVSimulationAgent",
    "InputClarifierAgent",
    "SimulationParameterAgent",
    "MechanicalInsightAgent",
    "ErrorDiagnosisAgent",
    "InputRewriteAgent",
    "AirspaceClarifierAgent",
    "VehicleClarifierAgent",
    "MissionClarifierAgent",
    "SynthesisAggregatorAgent",
    "PathGenerationAgent",
]


def __getattr__(name: str):
    if name == "TestAgent":
        from .test_agent import TestAgent
        return TestAgent
    elif name == "UAVSimulationAgent":
        from agents.mcp_sim.simulation_agent import UAVSimulationAgent
        return UAVSimulationAgent
    elif name in ("InputClarifierAgent", "UAVMissionManagerAgent"):
        from agents.mcp_sim.agent_input_clarifier import InputClarifierAgent
        return InputClarifierAgent
    elif name == "SimulationParameterAgent":
        from agents.mcp_sim.agent_parameter_generator import SimulationParameterAgent
        return SimulationParameterAgent
    elif name == "MechanicalInsightAgent":
        from agents.mcp_sim.agent_mechanical_insight import MechanicalInsightAgent
        return MechanicalInsightAgent
    elif name == "ErrorDiagnosisAgent":
        from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent
        return ErrorDiagnosisAgent
    elif name == "InputRewriteAgent":
        from agents.mcp_sim.agent_input_rewrite import InputRewriteAgent
        return InputRewriteAgent
    elif name == "AirspaceClarifierAgent":
        from agents.emcp_sim.agent_airspace_clarifier import AirspaceClarifierAgent
        return AirspaceClarifierAgent
    elif name == "VehicleClarifierAgent":
        from agents.emcp_sim.agent_vehicle_clarifier import VehicleClarifierAgent
        return VehicleClarifierAgent
    elif name == "MissionClarifierAgent":
        from agents.emcp_sim.agent_mission_clarifier import MissionClarifierAgent
        return MissionClarifierAgent
    elif name == "SynthesisAggregatorAgent":
        from agents.emcp_sim.agent_synthesis_aggregator import SynthesisAggregatorAgent
        return SynthesisAggregatorAgent
    elif name == "PathGenerationAgent":
        from agents.emcp_sim.agent_path_generation import PathGenerationAgent
        return PathGenerationAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
