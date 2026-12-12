# ExtendedMCPSIM

Autonomous multi-agent UAV mission planning, 3D trajectory feasibility simulation, and closed-loop error-recovery system.

ExtendedMCPSIM translates natural-language mission prompts into validated 3D flight trajectories and engineering feasibility reports using local LLMs served via **Ollama** alongside a deterministic 3D UAV physics, spatial clearance, battery energy, and optical coverage simulator (`uav_sim`).

---

## Architectures

The pipeline supports two selectable multi-agent architectures:

### 1. `mcp_sim` (MCP-SIM — 6-Agent Pipeline)
1. **Input Clarifier Agent** (`agents/mcp_sim/agent_input_clarifier.py`) — Infers missing operational parameters, evaluates `aircraft_specifications.txt`, and selects an optimal UAV platform.
2. **Simulation Parameter Agent** (`agents/mcp_sim/agent_parameter_generator.py`) — Translates the clarified mission into concrete 3D waypoints, sensor specs, and search-area parameters.
3. **UAV Simulation Agent** (`agents/mcp_sim/simulation_agent.py`) — Executes the 3D simulation (`uav_sim`) checking terrain/obstacle clearance, No-Fly Zones (NFZs), geofence bounds, battery SoC reserve, and optical sensor coverage.
4. **Error Diagnosis Agent** (`agents/mcp_sim/agent_error_diagnosis.py`) — Classifies failed or rejected runs as either `implementation_error` (routes back to Stage 2) or `parameter_error` (routes to Stage 5).
5. **Input Rewrite Agent** (`agents/mcp_sim/agent_input_rewrite.py`) — Revises the mission prompt with simulation telemetry and resubmits to Stage 1.
6. **Mechanical Insight Agent** (`agents/mcp_sim/agent_mechanical_insight.py`) — Generates an interpretable engineering summary and compiles a formatted PDF report (`agents/mcp_sim/report_pdf.py`).

### 2. `emcp_sim` (eMCP-SIM — 9-Agent Pipeline)
1. **Parallel Clarifiers** (`agents/emcp_sim/`):
   - **Airspace Clarifier Agent** — Extracts wind conditions, NFZs, obstacles, and environmental impacts.
   - **Vehicle Clarifier Agent** — Selects UAV platform, minimum turn radius, cruise speed, and energy limits.
   - **Mission Clarifier Agent** — Determines mission type, flight pattern, waypoints, and coverage requirements.
2. **Synthesis & Aggregator Agent** — Resolves conflicts across the three parallel clarifiers into a unified mission specification.
3. **Path Generation Agent** — Enforces vehicle turning radii and builds 3D Dubins / B-spline path segments.
4. **Reused Simulation, Recovery & Reporting Agents** — Uses `UAVSimulationAgent`, `ErrorDiagnosisAgent`, `InputRewriteAgent`, and `MechanicalInsightAgent` for closed-loop execution, recovery, and PDF reporting.

---

## Prerequisites

- **Python**: 3.10+ (verified with Python 3.14)
- **Ollama**: Installed and running locally at `http://localhost:11434` (required for running live agent pipelines; not required for unit tests).
- **LLM Model**: Default model is `gemma4:26b` (override with `--model`).

---

## Setup

### 1. Clone and enter the project directory

```bash
git clone <repository-url>
cd ExtendedMCPSIM
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install httpx numpy scipy shapely matplotlib pillow reportlab pytest pytest-asyncio
```

### 4. Start Ollama and pull the model

Ensure the Ollama service is running (`http://localhost:11434/api/chat`), then pull the default model (or another model of your choice):

```bash
ollama pull gemma4:26b
```

Verify Ollama is serving:
```bash
ollama list
```

---

## Running the Project

### Interactive Mode (Recommended)

Run the main entry point to select a pipeline architecture (`eMCP-SIM` or `MCP-SIM`) and choose from the 35 scenarios in `sample_user_inputs.txt`:

```bash
python main.py
```

In interactive mode, you can:
- Enter a scenario ID (`1`–`35`)
- Enter `a` to run all 35 scenarios consecutively
- Enter `r` to run a random scenario
- Enter `l` to list all scenarios
- Enter `m` to switch between `MCP-SIM` and `eMCP-SIM`
- Enter `q` to quit

### CLI Options

`main.py` supports direct non-interactive execution:

```bash
# List all 35 benchmark scenarios
python main.py --list

# Run a specific scenario with eMCP-SIM
python main.py --id 1 --pipeline emcp_sim

# Run a specific scenario with MCP-SIM and custom model/iterations
python main.py -i 5 -p mcp_sim --model gemma4:26b --max-iterations 15

# Batch-run all 35 scenarios consecutively
python main.py --all --pipeline emcp_sim
```

#### Available Arguments
| Flag | Description | Default |
|---|---|---|
| `-i`, `--id` | Scenario ID (`1`–`35`) from `sample_user_inputs.txt` | `None` |
| `-a`, `--all` | Run all 35 scenarios consecutively | `False` |
| `-l`, `--list` | List all 35 available scenarios and exit | `False` |
| `-p`, `--pipeline` | Pipeline architecture: `mcp_sim` or `emcp_sim` (CLI defaults to `mcp_sim` when `-i`/`-a` is used without `-p`; interactive prompt defaults to `emcp_sim`) | `None` |
| `--model` | Ollama model name used by all agents | `gemma4:26b` |
| `--max-iterations` | Maximum closed-loop retry iterations per scenario | `20` |
| `--non-interactive` | Run without interactive prompts | `False` |

### Standalone 3D Simulation Demo (No LLM Required)

To run the deterministic 3D UAV simulation scenarios (clearance, geofence, battery depletion, and sensor coverage) without calling Ollama:

```bash
python -m uav_sim.demo
```

This generates multi-panel 3D visualization PNGs inside `uav_sim/output/`.

---

## Outputs

- **MCP-SIM PDF Reports & Run Logs**: Saved per run under `MCP-SIM-Output/run_<timestamp>_.../` and `pipeline_run_output.json` (or `batch_pipeline_summary.json` for `--all`).
- **eMCP-SIM PDF Reports & Run Logs**: Saved per run under `eMCP-SIM-Output/run_<timestamp>_.../` and `emcp_pipeline_run_output.json` (or `emcp_batch_pipeline_summary.json` for `--all`).
- **3D Simulation Plots**: Temporary PNGs created in `uav_sim/output/` during pipeline runs are embedded into the compiled PDF report and cleaned up automatically after PDF generation.

---

## Running Tests

The unit test suite mocks Ollama HTTP calls via `httpx.MockTransport` and runs completely offline:

```bash
pytest -q
```

Or on Windows without activating the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Project Structure

```text
ExtendedMCPSIM/
├── main.py                         # CLI & interactive orchestrator for MCP-SIM and eMCP-SIM
├── aircraft_specifications.txt     # External UAV specs database (RQ-11B, ScanEagle, RQ-7B)
├── sample_user_inputs.txt          # 35 tiered UAV mission benchmark scenarios
├── agents/
│   ├── base_agent.py               # Async Ollama HTTP client & JSON response parser
│   ├── test_agent.py               # Diagnostic/test agent helper
│   ├── common/
│   │   ├── base_agent.py           # Re-export of BaseAgent
│   │   └── stage2_validator.py     # Violation scoring & deterministic geometry repair
│   ├── mcp_sim/                    # 6-agent MCP-SIM implementation + PDF compiler
│   └── emcp_sim/                   # 9-agent eMCP-SIM parallel clarifiers, synthesis & path gen
├── uav_sim/                        # 3D trajectory, DEM terrain, clearance, energy & coverage engine
│   ├── models.py                   # Waypoints, UAV specs, sensors, DEM, buildings, NFZs, geofence
│   ├── trajectory.py               # B-Spline & Dubins Airplane trajectory generators
│   ├── checker.py                  # Spatial clearance, geofence, energy & feasibility checks
│   ├── coverage.py                 # Optical footprint & search-area coverage simulator
│   ├── simulation.py               # Unified simulation runner
│   ├── visualizer.py               # 3D matplotlib visualization renderer
│   └── demo.py                     # Standalone simulation scenarios & environment constraints
└── tests/                          # Unit and integration tests (mocked LLM transport)
```
