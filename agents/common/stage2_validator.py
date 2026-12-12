"""Shared Stage 2 domain sanitization, fast pre-flight checks, and deterministic geometry repair.

Used symmetrically by both MCP-SIM (SimulationParameterAgent) and eMCP-SIM (PathGenerationAgent),
plus main.py retry/stagnation orchestration.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple


# Default environment obstacle & geofence fallback (matches uav_sim.demo.create_sample_environment)
_DEFAULT_GEOFENCE = (20.0, 480.0, 20.0, 480.0, 20.0, 100.0)
_DEFAULT_NFZ_BOXES = [
    ("NFZ-Alpha (Sensitive Facility)", 180.0, 260.0, 260.0, 340.0, 0.0, 120.0),
]
_DEFAULT_BUILDINGS = [
    ("Communication Tower", 130.0, 170.0, 130.0, 170.0, 0.0, 45.0),
    ("Cargo Terminal", 280.0, 340.0, 150.0, 210.0, 0.0, 28.0),
]


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _extract_obstacles(
    env_constraints: Optional[Dict[str, Any]] = None,
) -> Tuple[Tuple[float, float, float, float, float, float], List[Tuple[str, float, float, float, float, float, float]]]:
    """Returns (geofence_bounds, obstacle_boxes)."""
    if not isinstance(env_constraints, dict):
        return _DEFAULT_GEOFENCE, list(_DEFAULT_NFZ_BOXES) + list(_DEFAULT_BUILDINGS)

    gf = env_constraints.get("geofence") or {}
    xb = gf.get("x_bounds_m") or [20.0, 480.0]
    yb = gf.get("y_bounds_m") or [20.0, 480.0]
    geofence = (
        float(xb[0]) if len(xb) >= 2 else 20.0,
        float(xb[1]) if len(xb) >= 2 else 480.0,
        float(yb[0]) if len(yb) >= 2 else 20.0,
        float(yb[1]) if len(yb) >= 2 else 480.0,
        float(gf.get("min_altitude_m", 20.0)),
        float(gf.get("max_altitude_m", 100.0)),
    )

    boxes: List[Tuple[str, float, float, float, float, float, float]] = []
    for nfz in env_constraints.get("no_fly_zones") or []:
        if not isinstance(nfz, dict):
            continue
        ox, oy = nfz.get("x_bounds_m") or [], nfz.get("y_bounds_m") or []
        if len(ox) >= 2 and len(oy) >= 2:
            boxes.append((
                str(nfz.get("name", "NFZ")),
                float(ox[0]), float(ox[1]),
                float(oy[0]), float(oy[1]),
                float(nfz.get("min_altitude_m", 0.0)),
                float(nfz.get("max_altitude_m", 120.0)),
            ))
    for bld in env_constraints.get("buildings") or []:
        if not isinstance(bld, dict):
            continue
        ox, oy = bld.get("x_bounds_m") or [], bld.get("y_bounds_m") or []
        if len(ox) >= 2 and len(oy) >= 2:
            boxes.append((
                str(bld.get("name", "Building")),
                float(ox[0]), float(ox[1]),
                float(oy[0]), float(oy[1]),
                float(bld.get("base_altitude_m", 0.0)),
                float(bld.get("top_altitude_m", 50.0)),
            ))
    if not boxes:
        boxes = list(_DEFAULT_NFZ_BOXES) + list(_DEFAULT_BUILDINGS)
    return geofence, boxes


def compute_nfz_overlap_area(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    env_constraints: Optional[Dict[str, Any]] = None,
) -> float:
    """Computes total 2D overlap area between [min_x, max_x] x [min_y, max_y] and NFZs."""
    _, boxes = _extract_obstacles(env_constraints)
    total = 0.0
    for name, bx0, bx1, by0, by1, _, bz1 in boxes:
        if "nfz" in name.lower() or bz1 >= 100.0:
            ix = max(0.0, min(max_x, bx1) - max(min_x, bx0))
            iy = max(0.0, min(max_y, by1) - max(min_y, by0))
            total += ix * iy
    return total


def sanitize_domain_fields(
    config: Dict[str, Any],
    mission_source: Optional[Dict[str, Any]] = None,
    env_constraints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fixes out-of-domain values on existing fields without fabricating omitted required keys.

    Preserves missing-parameter rejection behavior when an LLM omits a required field
    like sensor.fov_degrees, while preventing impossible values such as fov_degrees=360.0,
    capacity_wh=0, reserve_ratio>=1.0, or unscaled min_coverage_area > box_area.
    """
    if not isinstance(config, dict):
        return config

    src = mission_source if isinstance(mission_source, dict) else {}
    op = src.get("operational_constraints") if isinstance(src.get("operational_constraints"), dict) else {}
    tech = src.get("technical_mission_specification") if isinstance(src.get("technical_mission_specification"), dict) else {}

    # Buffer distance sanity (only if key present and numeric/invalid)
    if "buffer_distance" in config and config["buffer_distance"] is not None:
        buf = _finite_float(config["buffer_distance"])
        if buf is None or buf <= 0.0:
            config["buffer_distance"] = 10.0
        elif buf > 35.0:
            config["buffer_distance"] = 25.0

    # UAV specification domain clamps (only fix existing invalid values)
    uav_spec = config.get("uav_spec")
    if isinstance(uav_spec, dict):
        if "capacity_wh" in uav_spec and uav_spec["capacity_wh"] is not None:
            cap = _finite_float(uav_spec["capacity_wh"])
            if cap is None or cap <= 0.0:
                fallback_cap = _finite_float(op.get("capacity_wh"))
                uav_spec["capacity_wh"] = fallback_cap if (fallback_cap and fallback_cap > 0.0) else 75.0
        if "power_consumption_watts" in uav_spec and uav_spec["power_consumption_watts"] is not None:
            pwr = _finite_float(uav_spec["power_consumption_watts"])
            if pwr is None or pwr <= 0.0:
                fallback_pwr = _finite_float(op.get("power_consumption_watts"))
                uav_spec["power_consumption_watts"] = fallback_pwr if (fallback_pwr and fallback_pwr > 0.0) else 160.0
        if "reserve_ratio" in uav_spec and uav_spec["reserve_ratio"] is not None:
            res = _finite_float(uav_spec["reserve_ratio"])
            if res is None or not (0.0 <= res < 1.0):
                uav_spec["reserve_ratio"] = 0.20

    # Sensor FOV domain clamps (only fix existing invalid values; do not create missing key)
    sensor = config.get("sensor")
    if isinstance(sensor, dict) and "fov_degrees" in sensor and sensor["fov_degrees"] is not None:
        fov = _finite_float(sensor["fov_degrees"])
        if fov is None or fov <= 0.0 or fov >= 180.0:
            rec_sensor = tech.get("recommended_sensor") if isinstance(tech.get("recommended_sensor"), dict) else {}
            rec_fov = _finite_float(rec_sensor.get("fov_degrees"))
            sensor["fov_degrees"] = rec_fov if (rec_fov and 10.0 <= rec_fov <= 140.0) else 70.0
        elif fov < 10.0:
            sensor["fov_degrees"] = 10.0
        elif fov > 150.0:
            sensor["fov_degrees"] = 140.0

    # Search area sanity & coverage scaling guard
    sa = config.get("search_area")
    if isinstance(sa, dict):
        has_box_keys = all(k in sa and sa[k] is not None for k in ("min_x", "min_y", "max_x", "max_y"))
        if has_box_keys:
            min_x = _finite_float(sa["min_x"])
            min_y = _finite_float(sa["min_y"])
            max_x = _finite_float(sa["max_x"])
            max_y = _finite_float(sa["max_y"])
            min_x = 50.0 if min_x is None else max(0.0, min(460.0, min_x))
            min_y = 50.0 if min_y is None else max(0.0, min(460.0, min_y))
            max_x = 450.0 if max_x is None else max(min_x + 40.0, min(500.0, max_x))
            max_y = 450.0 if max_y is None else max(min_y + 40.0, min(500.0, max_y))
            sa["min_x"], sa["min_y"], sa["max_x"], sa["max_y"] = min_x, min_y, max_x, max_y

            if "min_coverage_area" in sa and sa["min_coverage_area"] is not None:
                box_area = max(1.0, (max_x - min_x) * (max_y - min_y))
                nfz_overlap = compute_nfz_overlap_area(min_x, min_y, max_x, max_y, env_constraints)
                flyable_area = max(1000.0, box_area - nfz_overlap)
                min_cov = _finite_float(sa["min_coverage_area"])

                # Look up mission target percentage if specified
                rec_sa = tech.get("search_area") if isinstance(tech.get("search_area"), dict) else {}
                pct = _finite_float(rec_sa.get("target_coverage_pct")) or _finite_float(tech.get("target_coverage_pct"))
                ratio = (pct / 100.0) if (pct and 0.0 < pct <= 95.0) else 0.60

                if min_cov is None or min_cov <= 0.0:
                    sa["min_coverage_area"] = round(min(flyable_area * 0.90, flyable_area * ratio), 2)
                elif min_cov > 250000.0:
                    # Unscaled real-world area (e.g. km/mi pi*r^2) -> scale down cleanly
                    sa["min_coverage_area"] = round(min(flyable_area * 0.90, flyable_area * ratio), 2)
                elif min_cov > flyable_area:
                    # Impossible >= 100% flyable coverage (e.g. box_area when NFZ overlaps)
                    sa["min_coverage_area"] = round(0.90 * flyable_area, 2)
                elif min_cov > box_area:
                    sa["min_coverage_area"] = round(0.90 * flyable_area, 2)

    return config


def compute_violation_score(sim_result: Dict[str, Any]) -> float:
    """Computes a scalar severity score (0.0 = PASS; lower = closer to feasible)."""
    if not isinstance(sim_result, dict):
        return 1e9
    if not sim_result.get("rejected") and sim_result.get("passed"):
        return 0.0
    if sim_result.get("rejected"):
        missing = sim_result.get("missing_parameters") or []
        val_errs = sim_result.get("validation_errors") or []
        return 1_000_000.0 + 1000.0 * (len(missing) + len(val_errs))

    score = 0.0
    telem = sim_result.get("simulation_telemetry")
    if not isinstance(telem, dict):
        return 10_000.0

    gf = telem.get("geofence")
    if isinstance(gf, dict) and not gf.get("passed", True):
        margin = _finite_float(gf.get("min_boundary_margin_m"))
        breach = abs(margin) if (margin is not None and margin < 0.0) else 20.0
        score += 50.0 + breach * 10.0

    clr = telem.get("clearance")
    if isinstance(clr, dict) and not clr.get("passed", True):
        buf = _finite_float(clr.get("buffer_distance_m")) or 10.0
        min_d = _finite_float(clr.get("min_distance_overall_m"))
        deficit = max(1.0, buf - (min_d if min_d is not None else 0.0))
        score += 50.0 + deficit * 15.0 + 0.5 * float(clr.get("violation_count") or 0)

    eng = telem.get("energy")
    if isinstance(eng, dict) and not eng.get("passed", True):
        final_soc = _finite_float(eng.get("final_soc_pct")) or 0.0
        reserve = _finite_float(eng.get("reserve_target_pct")) or 20.0
        score += 30.0 + max(1.0, reserve - final_soc) * 5.0

    cov = telem.get("coverage")
    if isinstance(cov, dict) and not cov.get("passed", True):
        got_pct = _finite_float(cov.get("coverage_percentage")) or 0.0
        req_pct = _finite_float(cov.get("min_passing_percentage")) or 60.0
        score += 20.0 + max(1.0, req_pct - got_pct) * 3.0

    return round(score if score > 0.0 else 10.0, 3)


def preflight_diagnose_config(
    config: Dict[str, Any],
    env_constraints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Runs fast deterministic uav_sim validation (~20ms, zero LLM calls) on a candidate config."""
    from agents.mcp_sim.simulation_agent import UAVSimulationAgent
    from agents.mcp_sim.agent_error_diagnosis import ErrorDiagnosisAgent

    missing, val_errors = UAVSimulationAgent.validate_config(config)
    if missing or val_errors:
        err_msg = "; ".join(
            ([f"Missing: {', '.join(missing)}"] if missing else []) + list(val_errors)
        )
        return {
            "passed": False,
            "rejected": True,
            "violation_score": 1_000_000.0 + 1000.0 * (len(missing) + len(val_errors)),
            "telemetry": None,
            "summary": err_msg,
            "feedback": {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": err_msg,
                "root_causes": list(val_errors) + [f"Missing {m}" for m in missing],
                "corrective_guidance": "Fix all missing/invalid fields before running the simulation.",
            },
        }

    sim_agent = UAVSimulationAgent(log_file=None)
    try:
        sim = sim_agent.build_simulation_from_config(config)
        report = sim.run()
    except Exception as exc:
        return {
            "passed": False,
            "rejected": True,
            "violation_score": 1_000_000.0,
            "telemetry": None,
            "summary": str(exc),
            "feedback": {
                "error_category": "implementation_error",
                "route_to": "code_builder",
                "diagnosis_summary": str(exc),
                "root_causes": [str(exc)],
                "corrective_guidance": f"Fix simulation construction error: {exc}",
            },
        }

    telemetry = report.to_telemetry_dict()
    geom_notes = ErrorDiagnosisAgent._inspect_geometry_diagnostics(
        config,
        simulation_telemetry=telemetry,
        environment_constraints=env_constraints,
    )
    sim_like = {
        "passed": report.passed,
        "rejected": False,
        "simulation_telemetry": telemetry,
    }
    score = compute_violation_score(sim_like)

    if report.passed:
        return {
            "passed": True,
            "rejected": False,
            "violation_score": 0.0,
            "telemetry": telemetry,
            "summary": "Preflight passed all checks.",
            "feedback": None,
        }

    causes: List[str] = []
    gf = telemetry.get("geofence") or {}
    if not gf.get("passed", True):
        wb = gf.get("worst_breach") or {}
        causes.append(
            f"Geofence breach margin={wb.get('margin_m')}m ({', '.join(wb.get('breached_axes') or [])}) at {wb.get('position')}"
        )
    clr = telemetry.get("clearance") or {}
    if not clr.get("passed", True):
        for obs_name, v in (clr.get("worst_violations_by_obstacle") or {}).items():
            causes.append(
                f"Clearance '{obs_name}': {v.get('actual_distance')}m < {v.get('required_distance')}m at {v.get('position')}"
            )
    eng = telemetry.get("energy") or {}
    if not eng.get("passed", True):
        causes.append(
            f"Battery reserve deficit: final_soc={eng.get('final_soc_pct')}% < reserve={eng.get('reserve_target_pct')}%"
        )
    cov = telemetry.get("coverage") or {}
    if not cov.get("passed", True):
        causes.append(
            f"Coverage shortfall: {cov.get('coverage_percentage')}% < {cov.get('min_passing_percentage')}%"
        )

    guidance_parts = list(geom_notes) if geom_notes else list(causes)
    return {
        "passed": False,
        "rejected": False,
        "violation_score": score,
        "telemetry": telemetry,
        "summary": "; ".join(causes) or "Preflight feasibility failed.",
        "feedback": {
            "error_category": "implementation_error",
            "route_to": "code_builder",
            "diagnosis_summary": "; ".join(causes) or "Preflight simulation check failed.",
            "root_causes": causes,
            "geometric_diagnostics": geom_notes,
            "corrective_guidance": " | ".join(guidance_parts[:6]),
            "simulation_telemetry": telemetry,
        },
    }


def _segment_intersects_box_2d(
    x1: float, y1: float, x2: float, y2: float,
    bx0: float, bx1: float, by0: float, by1: float,
) -> bool:
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):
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


def _detour_segment_around_box(
    p1: Dict[str, float],
    p2: Dict[str, float],
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    margin: float,
    safe_min: float,
    safe_max: float,
) -> List[Dict[str, float]]:
    """Returns 1 or 2 intermediate detour waypoints around an inflated 2D box, choosing shorter path."""
    ex0 = max(safe_min, bx0 - margin)
    ex1 = min(safe_max, bx1 + margin)
    ey0 = max(safe_min, by0 - margin)
    ey1 = min(safe_max, by1 + margin)

    avg_z = round(0.5 * (p1["z"] + p2["z"]), 2)
    avg_v = round(0.5 * (p1["velocity"] + p2["velocity"]), 2)

    candidates = [
        [(ex0, ey0), (ex1, ey0)],  # South route
        [(ex0, ey1), (ex1, ey1)],  # North route
        [(ex0, ey0), (ex0, ey1)],  # West route
        [(ex1, ey0), (ex1, ey1)],  # East route
    ]

    best_pts: Optional[List[Tuple[float, float]]] = None
    best_len = float("inf")
    for cand in candidates:
        # Order pair so p1 -> c0 -> c1 -> p2 minimizes distance
        for pair in (cand, list(reversed(cand))):
            c0, c1 = pair
            # Only pick routes that don't place intermediate chord inside the inflated box
            if _segment_intersects_box_2d(p1["x"], p1["y"], c0[0], c0[1], bx0 - margin * 0.5, bx1 + margin * 0.5, by0 - margin * 0.5, by1 + margin * 0.5):
                continue
            if _segment_intersects_box_2d(c1[0], c1[1], p2["x"], p2["y"], bx0 - margin * 0.5, bx1 + margin * 0.5, by0 - margin * 0.5, by1 + margin * 0.5):
                continue
            total_d = (
                math.hypot(c0[0] - p1["x"], c0[1] - p1["y"])
                + math.hypot(c1[0] - c0[0], c1[1] - c0[1])
                + math.hypot(p2["x"] - c1[0], p2["y"] - c1[1])
            )
            if total_d < best_len:
                best_len = total_d
                best_pts = [c0, c1]

    if best_pts is None:
        # Fallback single-corner closest to midpoint
        mx = 0.5 * (p1["x"] + p2["x"])
        my = 0.5 * (p1["y"] + p2["y"])
        cx = ex0 if abs(mx - ex0) < abs(mx - ex1) else ex1
        cy = ey0 if abs(my - ey0) < abs(my - ey1) else ey1
        best_pts = [(cx, cy)]

    detours: List[Dict[str, float]] = []
    for dx_pt, dy_pt in best_pts:
        if math.hypot(dx_pt - p1["x"], dy_pt - p1["y"]) < 5.0 or math.hypot(dx_pt - p2["x"], dy_pt - p2["y"]) < 5.0:
            continue
        detours.append({
            "x": round(dx_pt, 2),
            "y": round(dy_pt, 2),
            "z": avg_z,
            "heading_deg": 0.0,
            "velocity": avg_v,
        })
    return detours


def _recompute_headings_from_path(waypoints: List[Dict[str, float]]) -> None:
    n = len(waypoints)
    if n < 2:
        return
    for i in range(n):
        if i < n - 1:
            dx = waypoints[i + 1]["x"] - waypoints[i]["x"]
            dy = waypoints[i + 1]["y"] - waypoints[i]["y"]
        else:
            dx = waypoints[i]["x"] - waypoints[i - 1]["x"]
            dy = waypoints[i]["y"] - waypoints[i - 1]["y"]
        if math.hypot(dx, dy) > 1e-3:
            waypoints[i]["heading_deg"] = round(math.degrees(math.atan2(dy, dx)), 2)


def _generate_nfz_safe_lawnmower(
    search_area: Dict[str, Any],
    turn_radius: float,
    z_alt: float,
    velocity: float,
    swath_width: float,
    buffer_dist: float,
    env_constraints: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, float]]:
    """Constructs a geofence-safe, Dubins-U-turn-safe, NFZ-clearing lawnmower sweep."""
    geofence, boxes = _extract_obstacles(env_constraints)
    gx0, gx1, gy0, gy1, _, _ = geofence

    # U-turns at top/bottom with heading +90/-90 sweep turn_radius meters beyond y_start/y_end,
    # while X bounds only need clearance from geofence edge plus optional margin.
    y_margin = max(25.0, turn_radius + 6.0) if turn_radius > 0 else 25.0
    x_margin = 25.0
    safe_min_x = gx0 + x_margin
    safe_max_x = gx1 - x_margin
    safe_min_y = min(160.0, gy0 + y_margin)
    safe_max_y = max(340.0, gy1 - y_margin)

    x_start = max(safe_min_x, float(search_area.get("min_x", 50.0)))
    x_end = min(safe_max_x, float(search_area.get("max_x", 450.0)))
    y_start = max(safe_min_y, float(search_area.get("min_y", 50.0)))
    y_end = min(safe_max_y, float(search_area.get("max_y", 450.0)))
    if x_end - x_start < 60.0:
        x_start, x_end = safe_min_x, safe_max_x
    if y_end - y_start < 60.0:
        y_start, y_end = safe_min_y, safe_max_y

    # Collect active NFZ/tall-obstacle X bands to avoid slicing straight through NFZ
    detour_margin = max(16.0, buffer_dist + 6.0)
    blocked_xbands: List[Tuple[float, float, float, float]] = []
    for name, bx0, bx1, by0, by1, _, bz1 in boxes:
        if z_alt <= bz1 + buffer_dist + 2.0 and ("nfz" in name.lower() or bz1 >= 100.0):
            blocked_xbands.append((bx0 - detour_margin, bx1 + detour_margin, by0 - detour_margin, by1 + detour_margin))

    # Track spacing >= 2*R + 2 for smooth 180-deg Dubins U-turns
    min_spacing = max(35.0, 2.0 * turn_radius + 2.0)
    target_spacing = max(min_spacing, min(140.0, swath_width * 0.85))
    span_x = x_end - x_start
    num_tracks = max(3, min(8, int(span_x // min_spacing) + 1))
    ideal_tracks = max(3, min(num_tracks, int(round(span_x / target_spacing)) + 1))

    # Generate initial candidate X tracks then resolve any track inside a blocked NFZ X-band
    xs = [x_start + i * (span_x / max(1, ideal_tracks - 1)) for i in range(ideal_tracks)]
    filtered_xs: List[float] = []
    for tx in xs:
        adjusted_tx = tx
        for fx0, fx1, _, _ in blocked_xbands:
            if fx0 <= adjusted_tx <= fx1:
                # Shift to whichever side of the blocked band is closer and leaves spacing >= min_spacing
                left_cand = max(safe_min_x, fx0 - 4.0)
                right_cand = min(safe_max_x, fx1 + 4.0)
                if abs(adjusted_tx - left_cand) <= abs(adjusted_tx - right_cand):
                    adjusted_tx = left_cand
                else:
                    adjusted_tx = right_cand
        if not filtered_xs or abs(adjusted_tx - filtered_xs[-1]) >= min_spacing * 0.92:
            filtered_xs.append(adjusted_tx)

    # Ensure transitions crossing blocked X-bands occur at a Y end outside the blocked Y-band
    raw_wps: List[Dict[str, float]] = []
    going_north = True
    for idx, tx in enumerate(filtered_xs):
        y0, y1 = (y_start, y_end) if going_north else (y_end, y_start)
        # Check if transition from previous track crosses a blocked box at y0
        if idx > 0:
            prev_tx = filtered_xs[idx - 1]
            for fx0, fx1, fy0, fy1 in blocked_xbands:
                if min(prev_tx, tx) < fx1 and max(prev_tx, tx) > fx0 and (fy0 <= y0 <= fy1):
                    # Flip track traversal direction so transition occurs at the opposite (safe) Y end
                    going_north = not going_north
                    y0, y1 = y1, y0
                    break
        hdg = 90.0 if going_north else -90.0
        raw_wps.append({"x": round(tx, 2), "y": round(y0, 2), "z": round(z_alt, 2), "heading_deg": hdg, "velocity": round(velocity, 2)})
        raw_wps.append({"x": round(tx, 2), "y": round(y1, 2), "z": round(z_alt, 2), "heading_deg": hdg, "velocity": round(velocity, 2)})
        going_north = not going_north

    return raw_wps


def repair_config_deterministically(
    config: Dict[str, Any],
    mission_source: Optional[Dict[str, Any]] = None,
    env_constraints: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Deterministically repairs common geometry, clearance, geofence, coverage, and energy failures.

    Returns (repaired_config, descriptions_of_applied_repairs).
    """
    cfg = copy.deepcopy(config)
    repairs: List[str] = []

    cfg = sanitize_domain_fields(cfg, mission_source=mission_source, env_constraints=env_constraints)
    pre = preflight_diagnose_config(cfg, env_constraints=env_constraints)
    if pre["passed"]:
        return cfg, repairs

    geofence, boxes = _extract_obstacles(env_constraints)
    gx0, gx1, gy0, gy1, gz0, gz1 = geofence
    traj_type = str(cfg.get("trajectory_type", "bspline")).strip().lower()
    tp = cfg.get("trajectory_params") if isinstance(cfg.get("trajectory_params"), dict) else {}
    turn_r = float(tp.get("min_turn_radius") or cfg.get("enforced_min_turn_radius_m") or 25.0)
    buf = float(cfg.get("buffer_distance") or 10.0)
    wps = cfg.get("waypoints") or []

    # 1. Raise waypoints flying too close to terrain or building tops
    safe_z_min = 58.0  # clears ~35m terrain + 10m buffer and 45m tower + 10m buffer
    raised_z = False
    for wp in wps:
        if wp["z"] < safe_z_min:
            wp["z"] = safe_z_min
            raised_z = True
        elif wp["z"] > gz1 - 5.0:
            wp["z"] = gz1 - 5.0
    if raised_z:
        repairs.append(f"Raised low waypoints to Z>={safe_z_min:.1f}m for terrain/tower clearance.")

    # 2. Geofence edge margin for Dubins turns & clamping inside [gx0, gx1] x [gy0, gy1]
    margin = max(15.0, min(110.0, turn_r + 5.0)) if traj_type == "dubins" else 15.0
    inset_x0, inset_x1 = gx0 + margin, gx1 - margin
    inset_y0, inset_y1 = gy0 + margin, gy1 - margin
    clamped_gf = False
    for wp in wps:
        ox, oy = wp["x"], wp["y"]
        nx = max(inset_x0, min(inset_x1, ox))
        ny = max(inset_y0, min(inset_y1, oy))
        if abs(nx - ox) > 1e-3 or abs(ny - oy) > 1e-3:
            wp["x"], wp["y"] = round(nx, 2), round(ny, 2)
            clamped_gf = True
    if clamped_gf:
        repairs.append(f"Inset waypoints to [{inset_x0:.0f}, {inset_x1:.0f}] for geofence/turn-radius safety.")

    # 3. Relocate any waypoint inside NFZ-Alpha + buffer, and detour intersecting chords
    detour_margin = max(14.0, buf + 5.0)
    detoured = False
    for wp in wps:
        for name, bx0, bx1, by0, by1, _, bz1 in boxes:
            if wp["z"] <= bz1 + buf + 2.0:
                if (bx0 - detour_margin <= wp["x"] <= bx1 + detour_margin) and (by0 - detour_margin <= wp["y"] <= by1 + detour_margin):
                    # Push out to nearest safe edge
                    dists = [
                        (abs(wp["x"] - (bx0 - detour_margin)), bx0 - detour_margin - 2.0, wp["y"]),
                        (abs(wp["x"] - (bx1 + detour_margin)), bx1 + detour_margin + 2.0, wp["y"]),
                        (abs(wp["y"] - (by0 - detour_margin)), wp["x"], by0 - detour_margin - 2.0),
                        (abs(wp["y"] - (by1 + detour_margin)), wp["x"], by1 + detour_margin + 2.0),
                    ]
                    dists.sort(key=lambda item: item[0])
                    _, nx, ny = dists[0]
                    wp["x"] = round(max(inset_x0, min(inset_x1, nx)), 2)
                    wp["y"] = round(max(inset_y0, min(inset_y1, ny)), 2)
                    detoured = True

    if len(wps) >= 2:
        new_wps = [wps[0]]
        for wp in wps[1:]:
            prev = new_wps[-1]
            inserted_detour: List[Dict[str, float]] = []
            for name, bx0, bx1, by0, by1, _, bz1 in boxes:
                if min(prev["z"], wp["z"]) <= bz1 + buf + 2.0:
                    if _segment_intersects_box_2d(
                        prev["x"], prev["y"], wp["x"], wp["y"],
                        bx0 - detour_margin, bx1 + detour_margin,
                        by0 - detour_margin, by1 + detour_margin,
                    ):
                        inserted_detour = _detour_segment_around_box(
                            prev, wp, bx0, bx1, by0, by1, detour_margin,
                            safe_min=max(inset_x0, inset_y0),
                            safe_max=min(inset_x1, inset_y1),
                        )
                        if inserted_detour:
                            detoured = True
                        break
            new_wps.extend(inserted_detour)
            new_wps.append(wp)
        wps = new_wps
        if detoured:
            repairs.append("Inserted NFZ/obstacle avoidance detours on colliding chords.")

    _recompute_headings_from_path(wps)
    cfg["waypoints"] = wps

    check = preflight_diagnose_config(cfg, env_constraints=env_constraints)
    if check["passed"]:
        return cfg, repairs

    # 4. If coverage, geofence, or curved clearance still fails, build a clean NFZ-safe lawnmower sweep
    telem = check.get("telemetry") or {}
    cov = telem.get("coverage") or {}
    gf_check = telem.get("geofence") or {}
    clr_check = telem.get("clearance") or {}
    if not cov.get("passed", True) or not gf_check.get("passed", True) or not clr_check.get("passed", True):
        sa = cfg.get("search_area") or {"min_x": 50.0, "min_y": 50.0, "max_x": 450.0, "max_y": 450.0}
        sensor = cfg.get("sensor") if isinstance(cfg.get("sensor"), dict) else {"name": "OpticalSensor", "fov_degrees": 80.0}
        fov = max(75.0, min(115.0, float(sensor.get("fov_degrees", 75.0))))
        sensor["fov_degrees"] = round(fov, 1)
        cfg["sensor"] = sensor
        z_sweep = max(65.0, min(88.0, float(wps[0]["z"]) if wps else 75.0))
        vel = float(wps[0]["velocity"]) if wps else 20.0
        est_swath = 2.0 * max(10.0, z_sweep - 20.4) * math.tan(math.radians(fov) / 2.0)

        sweep_wps = _generate_nfz_safe_lawnmower(
            search_area=sa,
            turn_radius=turn_r if traj_type == "dubins" else 20.0,
            z_alt=z_sweep,
            velocity=vel,
            swath_width=est_swath,
            buffer_dist=buf,
            env_constraints=env_constraints,
        )
        cfg["waypoints"] = sweep_wps
        repairs.append(
            f"Rebuilt NFZ-safe serpentine sweep (z={z_sweep:.0f}m, FOV={fov:.0f}deg, {len(sweep_wps)} WPs)."
        )

    # 5. Re-check energy & upgrade battery spec ONLY if energy deficit remains after path repair
    check2 = preflight_diagnose_config(cfg, env_constraints=env_constraints)
    telem2 = check2.get("telemetry") or {}
    eng2 = telem2.get("energy") or {}
    if not eng2.get("passed", True) and isinstance(cfg.get("uav_spec"), dict):
        consumed = _finite_float(eng2.get("consumed_wh")) or 0.0
        reserve = _finite_float(cfg["uav_spec"].get("reserve_ratio")) or 0.20
        needed_wh = max(75.0, math.ceil((consumed / max(0.2, 1.0 - reserve)) * 1.15))
        if needed_wh > float(cfg["uav_spec"].get("capacity_wh", 0.0)):
            cfg["uav_spec"]["capacity_wh"] = float(needed_wh)
            repairs.append(f"Adjusted battery capacity_wh to {needed_wh:.0f} Wh to satisfy reserve target.")

    # Sync path_segments if present (eMCP-SIM)
    if "path_segments" in cfg:
        final_wps = cfg["waypoints"]
        cfg["path_segments"] = [
            {
                "segment_id": idx + 1,
                "from_waypoint_idx": idx,
                "to_waypoint_idx": idx + 1,
                "segment_type": "dubins_turn" if traj_type == "dubins" else "bspline_arc",
                "turn_radius_m": round(turn_r, 2),
                "length_m": round(
                    math.sqrt(
                        (final_wps[idx + 1]["x"] - final_wps[idx]["x"]) ** 2
                        + (final_wps[idx + 1]["y"] - final_wps[idx]["y"]) ** 2
                        + (final_wps[idx + 1]["z"] - final_wps[idx]["z"]) ** 2
                    ),
                    2,
                ),
                "start_heading_deg": round(final_wps[idx]["heading_deg"], 2),
                "end_heading_deg": round(final_wps[idx + 1]["heading_deg"], 2),
            }
            for idx in range(max(0, len(final_wps) - 1))
        ]

    return cfg, repairs
