import asyncio
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Add project root and agents directory to sys.path so direct execution works
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_AGENTS_DIR = Path(__file__).resolve().parent.parent
_MCP_SIM_DIR = Path(__file__).resolve().parent
for _dir in (_PROJECT_ROOT, _AGENTS_DIR, _MCP_SIM_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import httpx

try:
    from agents.base_agent import BaseAgent
except ImportError:
    try:
        from base_agent import BaseAgent
    except ImportError:
        try:
            from ..base_agent import BaseAgent
        except ImportError:
            from agents.common.base_agent import BaseAgent

try:
    from uav_sim.demo import get_environment_constraints
except ImportError:
    get_environment_constraints = None

DEFAULT_LOG_PATH = _PROJECT_ROOT / "error_diagnosis_output.txt"

ERROR_DIAGNOSIS_SYSTEM_PROMPT = """You are the Error Diagnosis Agent for ExtendedMCPSIM.
Your responsibility is to analyze simulation rejections or failed simulation runs produced by the
Simulation Executor Agent and determine whether the failure is:
1. "implementation_error" -> Route back to "code_builder" (Stage 2 parameter/path generator):
   Use this ALWAYS when:
   - The simulation configuration/build failed due to missing fields, malformed JSON/types, fewer than 2 waypoints,
     invalid trajectory_type strings, invalid FOV/battery fields, or schema/formatting defects in the generated config; OR
   - The clarified mission constraints are physically feasible within the arena, and the failure stems from Stage 2's
     waypoint/sensor/trajectory construction—such as sparse waypoints (e.g., 4-waypoint outer perimeter loop instead of a
     multi-pass sweep) or B-spline overshoot outside the geofence, mismatched endpoint heading_deg values,
     compass-convention headings (0 deg = North instead of Cartesian 0 deg = +X East, 90 deg = +Y North) on Dubins
     trajectories, short (< 2 * R) non-collinear Dubins segments forcing ~360 deg loops, turn vertices placed within turn
     radius R of [20, 480] geofence edges, waypoint legs clipping an obstacle/NFZ, flight altitude Z too low (shrinking
     optical swath W or hitting the 45m Communication Tower below 55m), or sensor FOV / track spacing failing coverage
     despite feasible search area (min_coverage_area < 92% of flyable box area).
2. "parameter_error" -> Route to "input_rewrite" (InputRewriteAgent):
   Use this ONLY when the mission-level parameters/constraints themselves are physically or operationally infeasible
   within system limits and require revising the mission directive—such as requested altitude exceeding geofence Z bounds,
   insufficient UAV battery/endurance selection even on a direct path, unscaled or impossible coverage target (> 250,000 m^2
   or > 92% of an NFZ-overlapping flyable search box), or mission-level standoff/speed/turn-radius conflicts. Do NOT route
   a coverage shortfall to `input_rewrite` when `min_coverage_area <= 85%` of the flyable box area—route it to `code_builder`
   to add multi-pass sweep tracks, raise Z into [65, 95]m, or widen `fov_degrees`.

### 3D SIMULATION ENVIRONMENT LIMITS & PHYSICS (GROUND TRUTH):
- Arena Size: 500m x 500m local coordinate system (X: [0, 500], Y: [0, 500]).
- Operational Geofence: X in [20, 480], Y in [20, 480], Z (altitude) in [20.0, 100.0] meters.
- Terrain Elevation: ~15m to ~35m (mean ~20.4m).
- Obstacles & No-Fly Zones:
  * Communication Tower: X in [130, 170], Y in [130, 170], top = 45.0m (cleared overhead at Z >= 45 + buffer, e.g. >= 60m).
  * Cargo Terminal: X in [280, 340], Y in [150, 210], top = 28.0m (cleared overhead at Z >= 28 + buffer).
  * NFZ-Alpha (Sensitive Facility): X in [180, 260], Y in [260, 340], altitude [0.0, 120.0]m (area = 6,400 m^2; cannot fly over—must detour in X/Y).
- Supported Trajectory Types: Strictly 'bspline' or 'dubins' ONLY.
- Heading Convention: Mathematical Cartesian atan2(dy, dx): 0 deg = +X East, 90 deg = +Y North, ±180 deg = -X West, -90/270 deg = -Y South.
- Optical Sensor Footprint Formula: Square frustum swath width W = 2 * (z - z_ground) * tan(radians(fov_degrees) / 2).
  * ALTITUDE VS SWATH & TOWER CLEARANCE: W INCREASES linearly with Z. NEVER recommend lowering altitude Z (e.g. to 40-50m) to increase swath width or fix coverage—lowering Z shrinks W AND collides with the 45m tower. Raising Z into [65.0, 95.0]m (and/or increasing FOV) widens W and flies above all buildings cleanly.
- Telemetry & Diagnostics: Use `simulation_telemetry` (trajectory bounds, per-obstacle closest approach, worst geofence breach axes, effective swath width, uncovered region bounds, search-NFZ overlap) and `geometric_diagnostics` (closest waypoint segments, chord-vs-box crossing vs curved arc overshoot, unscaled coverage area checks, Dubins/B-spline checks) in FAILURE CONTEXT as authoritative ground truth.
  * CRITICAL DISTINCTION: If `geometric_diagnostics` reports that a straight waypoint chord `WP i->i+1` directly crosses or grazes an obstacle/NFZ + buffer box, do NOT instruct Stage 2 to merely increase `min_turn_radius` or adjust `heading_deg`—changing turn radius or heading cannot fix a crossing chord; instruct Stage 2 to move/replace the colliding waypoint(s) around the box (or raise Z >= 60-90m if the obstacle is a building <= 45m tall). Only advise turn-radius or heading changes when straight waypoint chords already clear the obstacle/NFZ and the breach is curved arc overshoot.
  * UNSCALED COVERAGE TARGET: If `geometric_diagnostics` reports `UNSCALED COVERAGE AREA` (where `min_coverage_area` exceeds the `search_area` box or `250,000 m^2` because an unscaled real-world mile/km radius was used in `pi * r^2`), instruct downstream agents to rescale coordinates/areas strictly into the `[20, 480] x [20, 480]` arena (`<= 211,600 m^2`) while keeping the user's coverage percentage—do NOT suggest reducing the coverage percentage over an unscaled kilometer radius.

Respond with strict JSON matching this schema:
{
  "error_category": "implementation_error" | "parameter_error",
  "route_to": "code_builder" | "input_rewrite",
  "diagnosis_summary": "string (Concise explanation of why the simulation failed or was rejected)",
  "root_causes": ["string (Specific root causes observed with exact telemetry values/segments)"],
  "corrective_guidance": "string (Specific, physics-grounded fix instructions citing exact bounds, segments, or formulas)"
}
"""


class ErrorDiagnosisAgent(BaseAgent):
    """
    Error Diagnosis Agent that extends BaseAgent to:
    - Inspect simulation rejections, runtime errors, and feasibility failures
    - Classify whether the error stems from code/config implementation or simulation parameters
    - Route recovery either back to Code Builder (SimulationParameterAgent) or to InputRewriteAgent
    """

    __test__ = False

    def __init__(
        self,
        role_name: str = "Error Diagnosis Agent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or ERROR_DIAGNOSIS_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.log_file = Path(log_file) if log_file else None

    async def generate_response(self, prompt: str, enforce_json: bool = True) -> Dict[str, Any]:
        """Sends prompt to LLM and records interaction to log file."""
        result = await super().generate_response(prompt=prompt, enforce_json=enforce_json)
        if self.log_file:
            self._save_interaction(prompt=prompt, result=result, enforce_json=enforce_json)
        return result

    def _save_interaction(self, prompt: str, result: Dict[str, Any], enforce_json: bool = True) -> None:
        """Appends interaction history to text log."""
        if not self.log_file:
            return
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = [
                "=" * 80,
                f"TIMESTAMP:       {timestamp}",
                f"AGENT ROLE:      {self.role_name}",
                f"MODEL:           {self.model_name}",
                f"OLLAMA URL:      {self.ollama_url}",
                f"JSON ENFORCED:   {enforce_json}",
                "-" * 80,
                "SYSTEM PROMPT:",
                self.system_prompt.strip(),
                "-" * 80,
                "USER PROMPT:",
                prompt.strip(),
                "-" * 80,
                "OUTPUT / RESPONSE:",
                json.dumps(result, indent=2) if isinstance(result, (dict, list)) else str(result),
                "=" * 80,
                "\n",
            ]
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write("\n".join(entry))
        except Exception as e:
            print(f"[{self.role_name}] Logging error to {self.log_file}: {e}")

    @staticmethod
    def _fallback_classification(error_context: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic classification fallback if the LLM response is malformed or unavailable."""
        rejected = bool(error_context.get("rejected"))
        missing = error_context.get("missing_parameters") or []
        val_errors = error_context.get("validation_errors") or []
        error_text = str(error_context.get("error") or "")

        is_schema_or_impl = rejected and (
            bool(missing)
            or any(
                token in " ".join(val_errors + [error_text]).lower()
                for token in (
                    "must be a",
                    "at least 2 waypoints",
                    "unsupported trajectory type",
                    "dictionary",
                    "finite number",
                    "non-empty string",
                )
            )
        )

        if is_schema_or_impl:
            return {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": error_text or "Simulation configuration failed schema/implementation validation.",
                "root_causes": [f"Missing parameter: {p}" for p in missing] + list(val_errors),
                "corrective_guidance": (
                    "Regenerate the complete simulation configuration with all required fields and valid types: "
                    f"{error_text}"
                ),
            }

        summary = error_text or "Simulation failed physical/operational feasibility checks."
        return {
            "error_category": "parameter_error",
            "route_to": "input_rewrite",
            "diagnosis_summary": summary,
            "root_causes": list(val_errors) if val_errors else [summary],
            "corrective_guidance": (
                "Revise mission altitude, waypoint routing, battery/speed profile, or search area bounds "
                "to satisfy airspace, energy, and coverage constraints."
            ),
        }

    def _normalize_diagnosis(
        self,
        raw: Dict[str, Any],
        error_context: Dict[str, Any],
        simulation_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Normalizes LLM diagnosis output and guarantees valid routing fields."""
        if not isinstance(raw, dict) or "error" in raw:
            return self._fallback_classification(error_context)

        category = str(raw.get("error_category", "")).strip().lower()
        route = str(raw.get("route_to", "")).strip().lower()

        if category not in ("implementation_error", "parameter_error"):
            if route in ("code_builder", "simulation_parameter_agent"):
                category = "implementation_error"
            elif route in ("input_rewrite", "input_rewrite_agent"):
                category = "parameter_error"
            else:
                return self._fallback_classification(error_context)

        expected_route = "code_builder" if category == "implementation_error" else "input_rewrite"
        if route not in ("code_builder", "input_rewrite"):
            route = expected_route

        root_causes = raw.get("root_causes")
        if not isinstance(root_causes, list) or not root_causes:
            root_causes = [str(error_context.get("error") or raw.get("diagnosis_summary") or "Simulation error")]

        diagnosis_summary = str(
            raw.get("diagnosis_summary") or error_context.get("error") or "Diagnosis completed."
        )
        corrective_guidance = str(
            raw.get("corrective_guidance")
            or "Adjust the configuration or mission constraints based on the identified root causes."
        )

        # Deterministic guard 1: Rejected configs (missing/invalid fields) always belong to code_builder
        if error_context.get("rejected"):
            category = "implementation_error"
            route = "code_builder"

        # Deterministic guard 2: Unscaled or >=92% NFZ-overlapping coverage target requires input_rewrite
        if isinstance(simulation_config, dict):
            sa = simulation_config.get("search_area")
            if isinstance(sa, dict):
                try:
                    sx0 = float(sa.get("min_x", 0.0))
                    sy0 = float(sa.get("min_y", 0.0))
                    sx1 = float(sa.get("max_x", 0.0))
                    sy1 = float(sa.get("max_y", 0.0))
                    min_cov = float(sa.get("min_coverage_area", 0.0))
                    box_area = max(0.0, sx1 - sx0) * max(0.0, sy1 - sy0)
                    # Subtract NFZ-Alpha overlap [180,260] x [260,340]
                    ov_x = max(0.0, min(sx1, 260.0) - max(sx0, 180.0))
                    ov_y = max(0.0, min(sy1, 340.0) - max(sy0, 260.0))
                    flyable = max(1.0, box_area - ov_x * ov_y)
                    if min_cov > 250000.0 or (box_area > 0.0 and min_cov > 0.92 * flyable):
                        category = "parameter_error"
                        route = "input_rewrite"
                        note = (
                            f"min_coverage_area ({min_cov:,.1f} m^2) exceeds feasible flyable box area "
                            f"({flyable:,.1f} m^2 after NFZ-Alpha exclusion); rescale target coverage to <= 85% of flyable area."
                        )
                        if note not in corrective_guidance:
                            corrective_guidance = f"{corrective_guidance} {note}".strip()
                except (TypeError, ValueError):
                    pass

        return {
            "error_category": category,
            "route_to": route,
            "diagnosis_summary": diagnosis_summary,
            "root_causes": [str(item) for item in root_causes],
            "corrective_guidance": corrective_guidance,
        }

    @staticmethod
    def _point_to_segment_dist_2d(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        """2D Euclidean distance from point (px, py) to line segment (x1, y1)->(x2, y2)."""
        dx, dy = x2 - x1, y2 - y1
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-9:
            return math.hypot(px - x1, py - y1)
        proj = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
        return math.hypot(px - (x1 + proj * dx), py - (y1 + proj * dy))

    @classmethod
    def _nearest_waypoint_segment(cls, pos: Any, wps: List[Dict[str, Any]]) -> Optional[str]:
        """Returns a concise description of the waypoint segment nearest to 3D position `pos`."""
        if not isinstance(pos, (list, tuple)) or len(pos) < 2 or len(wps) < 2:
            return None
        try:
            px, py = float(pos[0]), float(pos[1])
        except (TypeError, ValueError):
            return None

        best_idx = None
        best_dist = float("inf")
        best_pair = None
        for i in range(len(wps) - 1):
            w1, w2 = wps[i], wps[i + 1]
            if not isinstance(w1, dict) or not isinstance(w2, dict):
                continue
            try:
                x1, y1 = float(w1["x"]), float(w1["y"])
                x2, y2 = float(w2["x"]), float(w2["y"])
            except (KeyError, TypeError, ValueError):
                continue
            d = cls._point_to_segment_dist_2d(px, py, x1, y1, x2, y2)
            if d < best_dist:
                best_dist = d
                best_idx = i
                best_pair = (x1, y1, x2, y2)

        if best_idx is None or best_pair is None:
            return None
        x1, y1, x2, y2 = best_pair
        return (
            f"WP {best_idx}->{best_idx+1} [({x1:.1f}, {y1:.1f}) -> ({x2:.1f}, {y2:.1f})] "
            f"(2D offset {best_dist:.1f}m)"
        )

    @staticmethod
    def _segment_to_box_dist_3d(
        x1: float,
        y1: float,
        z1: float,
        x2: float,
        y2: float,
        z2: float,
        bx0: float,
        bx1: float,
        by0: float,
        by1: float,
        bz0: float,
        bz1: float,
    ) -> float:
        """Minimum 3D Euclidean distance from straight line segment p1->p2 to axis-aligned box."""
        # Fast analytical 2D distance when segment altitude stays completely outside [bz0, bz1] vs overlaps
        def _pt_box_2d(px: float, py: float) -> float:
            dx = max(bx0 - px, 0.0, px - bx1)
            dy = max(by0 - py, 0.0, py - by1)
            return math.hypot(dx, dy)

        def _seg_intersects_rect_2d() -> bool:
            dx = x2 - x1
            dy = y2 - y1
            t0, t1 = 0.0, 1.0
            for p, q in (
                (-dx, x1 - bx0),
                (dx, bx1 - x1),
                (-dy, y1 - by0),
                (dy, by1 - y1),
            ):
                if abs(p) <= 1e-12:
                    if q < 0.0:
                        return False
                else:
                    r = q / p
                    if p < 0.0:
                        if r > t1:
                            return False
                        if r > t0:
                            t0 = r
                    else:
                        if r < t0:
                            return False
                        if r < t1:
                            t1 = r
            return t0 <= t1

        if _seg_intersects_rect_2d():
            d2d = 0.0
        else:
            d2d = min(
                _pt_box_2d(x1, y1),
                _pt_box_2d(x2, y2),
                ErrorDiagnosisAgent._point_to_segment_dist_2d(bx0, by0, x1, y1, x2, y2),
                ErrorDiagnosisAgent._point_to_segment_dist_2d(bx1, by0, x1, y1, x2, y2),
                ErrorDiagnosisAgent._point_to_segment_dist_2d(bx0, by1, x1, y1, x2, y2),
                ErrorDiagnosisAgent._point_to_segment_dist_2d(bx1, by1, x1, y1, x2, y2),
            )

        # If altitude range overlaps [bz0, bz1], exact 3D distance equals 2D distance at overlap;
        # otherwise sample along chord to handle sloped climbs accurately.
        seg_z_min, seg_z_max = min(z1, z2), max(z1, z2)
        if seg_z_max >= bz0 and seg_z_min <= bz1:
            return d2d

        best = float("inf")
        for step in range(41):
            u = step / 40.0
            px = x1 + u * (x2 - x1)
            py = y1 + u * (y2 - y1)
            pz = z1 + u * (z2 - z1)
            dx = max(bx0 - px, 0.0, px - bx1)
            dy = max(by0 - py, 0.0, py - by1)
            dz = max(bz0 - pz, 0.0, pz - bz1)
            d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d3 < best:
                best = d3
        return best

    @classmethod
    def _inspect_geometry_diagnostics(
        cls,
        simulation_config: Optional[Dict[str, Any]],
        simulation_telemetry: Optional[Dict[str, Any]] = None,
        environment_constraints: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Inspects trajectory/sensor config and simulation telemetry for factual geometric diagnostics."""
        if not isinstance(simulation_config, dict):
            return []
        diagnostics: List[str] = []
        traj_type = str(simulation_config.get("trajectory_type") or "").strip().lower()
        wps = simulation_config.get("waypoints")
        if not isinstance(wps, list) or len(wps) < 2:
            return diagnostics

        tp = simulation_config.get("trajectory_params") if isinstance(simulation_config.get("trajectory_params"), dict) else {}
        try:
            turn_r = float(
                tp.get("min_turn_radius")
                or simulation_config.get("enforced_min_turn_radius_m")
                or 25.0
            )
        except (TypeError, ValueError):
            turn_r = 25.0

        def _ang_diff(a: float, b: float) -> float:
            return abs((a - b + 180.0) % 360.0 - 180.0)

        if traj_type == "dubins":
            for i in range(len(wps) - 1):
                w1, w2 = wps[i], wps[i + 1]
                if not isinstance(w1, dict) or not isinstance(w2, dict):
                    continue
                try:
                    x1, y1, h1 = float(w1["x"]), float(w1["y"]), float(w1["heading_deg"])
                    x2, y2, h2 = float(w2["x"]), float(w2["y"]), float(w2["heading_deg"])
                except (KeyError, TypeError, ValueError):
                    continue
                dist = math.hypot(x2 - x1, y2 - y1)
                if dist > 1.0:
                    leg_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
                    if _ang_diff(h1, leg_deg) > 65.0 and _ang_diff(h2, leg_deg) > 65.0:
                        diagnostics.append(
                            f"Segment {i}->{i+1} travels at {leg_deg:.1f} deg (Cartesian), "
                            f"but headings are {h1:.1f}->{h2:.1f} deg (likely compass vs Cartesian 0=+X, 90=+Y mismatch)."
                        )
                if 1.0 < dist < (2.0 * turn_r) and _ang_diff(h1, h2) > 20.0:
                    diagnostics.append(
                        f"Segment {i}->{i+1} length {dist:.1f}m < 2*R ({2.0*turn_r:.1f}m) with heading change "
                        f"{_ang_diff(h1, h2):.1f} deg, forcing a ~360 deg Dubins loop."
                    )

            for i, wp in enumerate(wps):
                if not isinstance(wp, dict):
                    continue
                try:
                    x, y = float(wp["x"]), float(wp["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                if x < 20.0 + turn_r or x > 480.0 - turn_r or y < 20.0 + turn_r or y > 480.0 - turn_r:
                    diagnostics.append(
                        f"Waypoint {i} ({x:.1f}, {y:.1f}) is within turn radius R={turn_r:.1f}m of the [20, 480] "
                        f"geofence boundary; a U-turn of radius R sweeps R meters beyond the turn vertex."
                    )
                    break

        sensor = simulation_config.get("sensor")
        if isinstance(sensor, dict) and sensor.get("fov_degrees") is not None:
            try:
                fov = float(sensor["fov_degrees"])
                z_vals = [float(w["z"]) for w in wps if isinstance(w, dict) and w.get("z") is not None]
                mean_z = sum(z_vals) / len(z_vals) if z_vals else 60.0
                est_agl = max(0.0, mean_z - 20.4)
                est_swath = 2.0 * est_agl * math.tan(math.radians(fov) / 2.0)
                if fov < 60.0:
                    diagnostics.append(
                        f"Sensor FOV is narrow ({fov:.1f} deg), yielding an estimated ground swath width of "
                        f"{est_swath:.1f}m at ~{est_agl:.1f}m AGL (W = 2 * AGL * tan(FOV/2))."
                    )
            except (TypeError, ValueError):
                pass

        # Collect obstacle/NFZ boxes for straight-chord vs curved-arc attribution
        env_data = environment_constraints
        if env_data is None and get_environment_constraints is not None:
            try:
                env_data = get_environment_constraints()
            except Exception:
                env_data = None

        obstacle_boxes: Dict[str, tuple[float, float, float, float, float, float]] = {}
        if isinstance(env_data, dict):
            for nfz in env_data.get("no_fly_zones") or []:
                if isinstance(nfz, dict) and nfz.get("name"):
                    xb = nfz.get("x_bounds_m") or []
                    yb = nfz.get("y_bounds_m") or []
                    if len(xb) >= 2 and len(yb) >= 2:
                        obstacle_boxes[str(nfz["name"])] = (
                            float(xb[0]), float(xb[1]),
                            float(yb[0]), float(yb[1]),
                            float(nfz.get("min_altitude_m", 0.0)),
                            float(nfz.get("max_altitude_m", 120.0)),
                        )
            for bld in env_data.get("buildings") or []:
                if isinstance(bld, dict) and bld.get("name"):
                    xb = bld.get("x_bounds_m") or []
                    yb = bld.get("y_bounds_m") or []
                    if len(xb) >= 2 and len(yb) >= 2:
                        obstacle_boxes[str(bld["name"])] = (
                            float(xb[0]), float(xb[1]),
                            float(yb[0]), float(yb[1]),
                            float(bld.get("base_altitude_m", 0.0)),
                            float(bld.get("top_altitude_m", 50.0)),
                        )

        # Collect telemetry-backed violation diagnostics first so per-segment notes never truncate them
        telemetry_diags: List[str] = []
        if isinstance(simulation_telemetry, dict):
            gf = simulation_telemetry.get("geofence")
            if isinstance(gf, dict) and not gf.get("passed", True):
                wb = gf.get("worst_breach")
                if isinstance(wb, dict):
                    seg_desc = cls._nearest_waypoint_segment(wb.get("position"), wps)
                    axes = ", ".join(wb.get("breached_axes") or []) or "geofence boundary"
                    if seg_desc:
                        telemetry_diags.append(
                            f"Worst geofence breach ({axes}, margin {wb.get('margin_m')}m at pos={wb.get('position')}) "
                            f"occurred nearest {seg_desc}."
                        )

            clr = simulation_telemetry.get("clearance")
            if isinstance(clr, dict) and not clr.get("passed", True):
                try:
                    req_buf = float(simulation_config.get("buffer_distance") or clr.get("required_buffer_m") or 10.0)
                except (TypeError, ValueError):
                    req_buf = 10.0
                worst_obs = clr.get("worst_violations_by_obstacle") or {}
                for obs_name, v in worst_obs.items():
                    seg_desc = cls._nearest_waypoint_segment(v.get("position"), wps)
                    if seg_desc:
                        telemetry_diags.append(
                            f"Worst clearance violation vs '{obs_name}' (dist={v.get('actual_distance')}m < "
                            f"req={v.get('required_distance')}m at pos={v.get('position')}) occurred nearest {seg_desc}."
                        )
                    box = obstacle_boxes.get(obs_name)
                    if box is not None:
                        bx0, bx1, by0, by1, bz0, bz1 = box
                        crossing_chords: List[str] = []
                        for i in range(len(wps) - 1):
                            w1, w2 = wps[i], wps[i + 1]
                            if not isinstance(w1, dict) or not isinstance(w2, dict):
                                continue
                            try:
                                x1, y1, z1 = float(w1["x"]), float(w1["y"]), float(w1.get("z", 60.0))
                                x2, y2, z2 = float(w2["x"]), float(w2["y"]), float(w2.get("z", 60.0))
                            except (KeyError, TypeError, ValueError):
                                continue
                            cdist = cls._segment_to_box_dist_3d(
                                x1, y1, z1, x2, y2, z2, bx0, bx1, by0, by1, bz0, bz1
                            )
                            if cdist < req_buf:
                                crossing_chords.append(
                                    f"WP {i}->{i+1} [({x1:.1f}, {y1:.1f})->({x2:.1f}, {y2:.1f})] (chord dist={cdist:.2f}m)"
                                )
                        if crossing_chords:
                            if bz1 + req_buf <= 95.0:
                                z_hint = (
                                    f"Z:[{bz0:.0f},{bz1:.0f}]m — either raise flight altitude to Z >= {bz1 + req_buf + 2.0:.0f}m "
                                    f"to pass cleanly overhead OR relocate waypoints horizontally around X/Y"
                                )
                            else:
                                z_hint = (
                                    f"Z:[{bz0:.0f},{bz1:.0f}]m — extends above geofence ceiling; CANNOT fly over, "
                                    f"MUST relocate waypoints horizontally around the box"
                                )
                            telemetry_diags.append(
                                f"CHORD CROSSING: Straight waypoint segment(s) {', '.join(crossing_chords)} directly cross/graze "
                                f"'{obs_name}' + {req_buf:.1f}m buffer (box X:[{bx0:.0f},{bx1:.0f}], Y:[{by0:.0f},{by1:.0f}], {z_hint}). "
                                f"Changing min_turn_radius or heading_deg alone CANNOT fix a crossing chord; relocate waypoints around the box."
                            )
                        else:
                            telemetry_diags.append(
                                f"CURVED ARC OVERSHOOT: All straight waypoint chords clear '{obs_name}' by >= {req_buf:.1f}m; "
                                f"the breach comes from curved {traj_type or 'trajectory'} arc bulging (turn radius / heading geometry)."
                            )

            cov = simulation_telemetry.get("coverage")
            if isinstance(cov, dict) and not cov.get("passed", True):
                swath = cov.get("sensor_swath_width_m")
                ub = cov.get("uncovered_bounds_m")
                ov = cov.get("search_area_nfz_overlap_m2")
                got_m2 = cov.get("search_area_covered_m2")
                req_m2 = cov.get("min_coverage_area_required_m2")
                got_pct = cov.get("coverage_percentage")
                req_pct = cov.get("min_passing_percentage")
                cov_parts = []
                if got_m2 is not None and req_m2 is not None:
                    cov_parts.append(
                        f"achieved={got_m2:,.1f} m^2 ({got_pct}%) vs required={req_m2:,.1f} m^2 ({req_pct}%)"
                    )
                if isinstance(swath, dict):
                    cov_parts.append(f"mean swath={swath.get('mean')}m @ mean AGL={cov.get('mean_agl_m')}m")
                if ub:
                    cov_parts.append(f"uncovered bounds X=[{ub[0]}, {ub[2]}]m, Y=[{ub[1]}, {ub[3]}]m")
                if ov:
                    cov_parts.append(f"search_area overlaps NFZ by {ov} m^2")
                if cov_parts:
                    telemetry_diags.append("Coverage shortfall telemetry: " + "; ".join(cov_parts) + ".")
                if len(wps) <= 6:
                    telemetry_diags.append(
                        f"SPARSE WAYPOINTS COVERAGE DEFICIT: Only {len(wps)} waypoints cannot fill the search box; "
                        f"build a multi-pass parallel lawnmower/grid sweep (e.g., N-S passes in West X<=165 and East X>=275 "
                        f"corridors connected above/below NFZ-Alpha, or split E-W passes) with track spacing <= 0.85 * swath."
                    )
                try:
                    z_vals = [float(w["z"]) for w in wps if isinstance(w, dict) and w.get("z") is not None]
                    mean_z = sum(z_vals) / len(z_vals) if z_vals else 60.0
                    fov_val = float((simulation_config.get("sensor") or {}).get("fov_degrees") or 70.0)
                    if mean_z < 65.0 or fov_val < 80.0:
                        telemetry_diags.append(
                            f"NARROW SWATH ALTITUDE/FOV: Current mean Z={mean_z:.1f}m, FOV={fov_val:.1f}deg. "
                            f"Raising altitude Z into [70, 95]m (above the 45m tower) and/or widening FOV (80-110 deg) "
                            f"widens ground swath W = 2 * AGL * tan(FOV/2) without lowering Z."
                        )
                except (TypeError, ValueError):
                    pass

        # Detect unscaled real-world mile/km min_coverage_area exceeding search box or 500x500 arena
        search_area = simulation_config.get("search_area")
        if isinstance(search_area, dict):
            try:
                sx0 = float(search_area.get("min_x", 0.0))
                sy0 = float(search_area.get("min_y", 0.0))
                sx1 = float(search_area.get("max_x", 0.0))
                sy1 = float(search_area.get("max_y", 0.0))
                min_cov = float(search_area.get("min_coverage_area", 0.0))
                box_area = max(0.0, sx1 - sx0) * max(0.0, sy1 - sy0)
                if min_cov > 250000.0 or (box_area > 0.0 and min_cov > box_area):
                    telemetry_diags.append(
                        f"UNSCALED COVERAGE AREA: search_area.min_coverage_area ({min_cov:,.1f} m^2) exceeds the "
                        f"search_area box ({box_area:,.1f} m^2) / 500x500 arena (250,000 m^2 max; geofence [20, 480] = 211,600 m^2). "
                        f"It was computed from unscaled real-world miles/km (e.g., pi*r^2) instead of arena meters [0, 500]. "
                        f"Keep the user's target percentage (e.g. 60%) and recompute min_coverage_area strictly from the scaled arena box minus NFZ overlap."
                    )
            except (TypeError, ValueError):
                pass

        return (telemetry_diags + diagnostics)[:12]

    async def diagnose_error(
        self,
        error_context: Dict[str, Any],
        simulation_config: Optional[Dict[str, Any]] = None,
        clarified_mission: Optional[Dict[str, Any]] = None,
        environment_constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Determines whether a simulation failure/rejection is an implementation_error
        (routed to code_builder / Stage 2) or a parameter_error
        (routed to input_rewrite / InputRewriteAgent).
        """
        sim_telemetry = error_context.get("simulation_telemetry")
        payload = {
            "simulation_outcome": {
                "status": error_context.get("status"),
                "rejected": error_context.get("rejected", False),
                "passed": error_context.get("passed", False),
                "error": error_context.get("error"),
                "missing_parameters": error_context.get("missing_parameters", []),
                "validation_errors": error_context.get("validation_errors", []),
                "report_summary": error_context.get("report_summary"),
                "simulation_telemetry": sim_telemetry,
            },
            "simulation_config": simulation_config or {},
            "clarified_mission": clarified_mission or {},
        }
        geom_notes = self._inspect_geometry_diagnostics(
            simulation_config,
            simulation_telemetry=sim_telemetry,
            environment_constraints=environment_constraints,
        )
        if geom_notes:
            payload["geometric_diagnostics"] = geom_notes
        if environment_constraints is not None:
            payload["environment_constraints"] = environment_constraints
        prompt = (
            "Diagnose the following UAV simulation rejection or feasibility failure.\n"
            "Classify it strictly as 'implementation_error' (route_to: 'code_builder') or "
            "'parameter_error' (route_to: 'input_rewrite').\n\n"
            f"FAILURE CONTEXT:\n{json.dumps(payload, indent=2)}"
        )
        raw = await self.generate_response(prompt=prompt, enforce_json=True)
        return self._normalize_diagnosis(raw, error_context, simulation_config=simulation_config)


async def _main():
    print("=" * 80)
    print(" Error Diagnosis Agent Demo")
    print("=" * 80)
    agent = ErrorDiagnosisAgent()
    print(f"Agent Role: {agent.role_name}")
    print(f"Model Name: {agent.model_name}")

    sample_error = {
        "status": "REJECTED",
        "rejected": True,
        "passed": False,
        "error": "Missing required simulation parameters: sensor, search_area",
        "missing_parameters": ["sensor", "search_area"],
        "validation_errors": [],
    }
    diagnosis = await agent.diagnose_error(error_context=sample_error)
    print(json.dumps(diagnosis, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
