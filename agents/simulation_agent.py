"""
Forwarding proxy module for backwards compatibility.
UAVSimulationAgent has moved to agents.mcp_sim.simulation_agent.
"""
from agents.mcp_sim.simulation_agent import (
    UAVSimulationAgent,
    SIMULATION_AGENT_SYSTEM_PROMPT,
    DEFAULT_LOG_PATH,
    DEFAULT_OUTPUT_DIR,
)

__all__ = [
    "UAVSimulationAgent",
    "SIMULATION_AGENT_SYSTEM_PROMPT",
    "DEFAULT_LOG_PATH",
    "DEFAULT_OUTPUT_DIR",
]

if __name__ == "__main__":
    import asyncio
    from agents.mcp_sim.simulation_agent import _main
    asyncio.run(_main())
