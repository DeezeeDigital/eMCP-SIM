"""PDF report compiler for Mechanical Insight Agent outputs in ExtendedMCPSIM."""

from __future__ import annotations

import math
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


# Color Palette (clean aerospace engineering report theme)
NAVY_DARK = colors.HexColor("#0F1E36")
BLUE_ACCENT = colors.HexColor("#1E4E9E")
BLUE_BULLET = colors.HexColor("#2563EB")
BANNER_START = colors.HexColor("#E6F0FD")
BANNER_END = colors.HexColor("#F4F8FF")
SIDEBAR_BG = colors.HexColor("#F2F4F8")
BORDER_GRAY = colors.HexColor("#CBD5E1")
DIVIDER_GRAY = colors.HexColor("#DCE2EC")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#5A6778")
PASS_BG = colors.HexColor("#DCFCE7")
PASS_BORDER = colors.HexColor("#86EFAC")
PASS_TEXT = colors.HexColor("#166534")
FAIL_BG = colors.HexColor("#FEE2E2")
FAIL_BORDER = colors.HexColor("#FCA5A5")
FAIL_TEXT = colors.HexColor("#991B1B")
EMCP_BG = colors.HexColor("#E0E7FF")
EMCP_BORDER = colors.HexColor("#6366F1")
EMCP_TEXT = colors.HexColor("#312E81")
MCP_BG = colors.HexColor("#E2E8F0")
MCP_BORDER = colors.HexColor("#64748B")
MCP_TEXT = colors.HexColor("#1E293B")
TABLE_ALT_BG = colors.HexColor("#F8FAFC")


def _clean_text(value: Any, fallback: str = "N/A") -> str:
    """Normalizes values to clean single-line/readable strings."""
    if value is None:
        return fallback
    text = str(value).replace("`", "").strip()
    return text if text else fallback


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncates text cleanly at sentence or word boundary."""
    if len(text) <= max_chars:
        return text
    snippet = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{snippet}..."


def _parse_report_summary(summary_text: Optional[str]) -> List[Tuple[str, str, str, str]]:
    """Extracts structured check rows from FeasibilityReport.summary() text."""
    if not summary_text:
        return []

    rows: List[Tuple[str, str, str, str]] = []

    def _find(pattern: str, text: str = summary_text) -> Optional[str]:
        m = re.search(pattern, summary_text)
        return str(m.group(1)).strip() if m else None

    # 1. Spatial Clearance
    sc_status = _find(r"1\. SPATIAL CLEARANCE CHECK:\s*\n\s*-\s*Status\s*:\s*(\w+)")
    if sc_status:
        req_buf = _find(r"Required Buffer\s*:\s*([^\n]+)") or "-"
        min_obs = _find(r"Min Obstacle Clearance\s*:\s*([^\n]+)") or "-"
        min_ter = _find(r"Min Terrain Clearance\s*:\s*([^\n]+)") or "-"
        alerts = _find(r"Total Clearance Alerts\s*:\s*([^\n]+)") or "0"
        rows.append((
            "Spatial Clearance",
            sc_status,
            f"Terrain {min_ter}, Obs {min_obs}",
            f"Buffer >= {req_buf} ({alerts} alerts)",
        ))

    # 2. Geofence
    gf_status = _find(r"2\. GEOFENCE ADHERENCE CHECK:\s*\n\s*-\s*Status\s*:\s*(\w+)")
    if gf_status:
        margin = _find(r"Min Boundary Margin\s*:\s*([^\n]+)") or "-"
        breaches = _find(r"Geofence Breaches\s*:\s*([^\n]+)") or "0"
        rows.append((
            "Geofence Adherence",
            gf_status,
            f"Min Margin {margin}",
            f"Margin >= 0 m ({breaches} breaches)",
        ))

    # 3. Energy
    en_status = _find(r"3\. PROPULSION & BATTERY ENERGY CHECK:\s*\n\s*-\s*Status\s*:\s*(\w+)")
    if en_status:
        consumed = _find(r"Energy Consumed\s*:\s*([^\n]+)") or "-"
        final_soc = _find(r"Final Battery SoC\s*:\s*([^\n]+)") or "-"
        reserve = _find(r"Reserve Target SoC\s*:\s*([^\n]+)") or "-"
        rows.append((
            "Propulsion & Battery",
            en_status,
            f"SoC {final_soc} (Used {consumed.split('(')[0].strip()})",
            f"Reserve >= {reserve.split('(')[0].strip()}",
        ))

    # 4. Optical Coverage
    cov_status = _find(r"4\. OPTICAL SENSOR & SEARCH AREA COVERAGE:\s*\n\s*-\s*Status\s*:\s*(\w+)")
    if cov_status:
        achieved = _find(r"Achieved Coverage\s*:\s*([^\n]+)") or "-"
        covered = _find(r"Search Area Covered\s*:\s*([^\n]+)") or "-"
        min_pct = _find(r"Minimum Passing Percentage\s*:\s*([^\n]+)") or "-"
        rows.append((
            "Optical Sensor Coverage",
            cov_status,
            f"{achieved} ({covered})",
            f"Target >= {min_pct.split('(')[0].strip()}",
        ))

    return rows


def _generate_tactical_2d_map(
    sim_config: Dict[str, Any],
    passed: bool,
    output_png: Path,
) -> Path:
    """Renders a crisp square 2D tactical path & NFZ map for the Page 1 sidebar."""
    waypoints = sim_config.get("waypoints", []) or []
    traj_type = str(sim_config.get("trajectory_type", "bspline")).strip().lower()
    buffer_dist = float(sim_config.get("buffer_distance", 10.0) or 10.0)
    search_area = sim_config.get("search_area") or {}

    fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FCFDFE")

    # Try to load standard simulation environment & reconstruct continuous trajectory
    terrain_drawn = False
    traj_pts: Optional[np.ndarray] = None
    try:
        from uav_sim.demo import create_sample_environment
        from uav_sim.models import Waypoint as SimWaypoint
        from uav_sim.simulation import UAVSimulation

        dem, obstacles, geofence = create_sample_environment()

        # Subtle terrain contours
        grid_x, grid_y = np.meshgrid(dem.x_grid, dem.y_grid, indexing="ij")
        ax.contourf(grid_x, grid_y, dem.elevation_grid, levels=10, cmap="terrain", alpha=0.18, zorder=1)
        terrain_drawn = True

        # Geofence box
        gx, gy = geofence.boundary_polygon.exterior.xy
        ax.plot(gx, gy, color="#2563EB", linestyle="--", linewidth=1.1, alpha=0.75, label="Geofence", zorder=3)

        # Obstacles & NFZs
        for obs in obstacles:
            ox, oy = obs.polygon.exterior.xy
            if obs.__class__.__name__ == "NoFlyZone":
                ax.fill(ox, oy, facecolor="#EF4444", edgecolor="#991B1B", linewidth=1.2, alpha=0.28, zorder=4)
                cx, cy = obs.polygon.centroid.x, obs.polygon.centroid.y
                ax.text(cx, cy, "NFZ-Alpha", fontsize=7, fontweight="bold", color="#991B1B",
                        ha="center", va="center", zorder=6)
            else:
                ax.fill(ox, oy, facecolor="#64748B", edgecolor="#334155", linewidth=1.0, alpha=0.45, zorder=4)
                cx, cy = obs.polygon.centroid.x, obs.polygon.centroid.y
                short_name = obs.name.replace("Communication ", "Comm ").replace("Terminal", "Term.")
                ax.text(cx, cy, short_name, fontsize=5.8, fontweight="bold", color="#1E293B",
                        ha="center", va="center", zorder=6)

        if len(waypoints) >= 2:
            sim_wps = [
                SimWaypoint.from_degrees(
                    x=float(wp["x"]),
                    y=float(wp["y"]),
                    z=float(wp["z"]),
                    heading_deg=float(wp.get("heading_deg", 0.0)),
                    velocity=float(wp.get("velocity", 15.0)),
                )
                for wp in waypoints
            ]
            traj_params = sim_config.get("trajectory_params")
            if not isinstance(traj_params, dict):
                traj_params = None
            sim = UAVSimulation(
                waypoints=sim_wps,
                terrain=dem,
                obstacles=obstacles,
                geofence=geofence,
                buffer_distance=buffer_dist,
                trajectory_type=traj_type if traj_type in ("bspline", "dubins") else "bspline",
                trajectory_params=traj_params,
            )
            traj = sim.build_trajectory()
            samples = traj.sample_temporal(dt=0.05)
            traj_pts = np.array([s.position for s in samples])
    except Exception:
        pass

    if not terrain_drawn:
        # Fallback environment boxes
        nfz_patch = mpatches.Rectangle((180, 260), 80, 80, facecolor="#EF4444", edgecolor="#991B1B", alpha=0.28, zorder=4)
        ax.add_patch(nfz_patch)
        ax.text(220, 300, "NFZ-Alpha", fontsize=7, fontweight="bold", color="#991B1B", ha="center", va="center", zorder=6)
        ax.plot([20, 480, 480, 20, 20], [20, 20, 480, 480, 20], color="#2563EB", linestyle="--", linewidth=1.1, zorder=3)

    # Search area box
    if search_area and all(k in search_area for k in ("min_x", "min_y", "max_x", "max_y")):
        sx0, sy0 = float(search_area["min_x"]), float(search_area["min_y"])
        sx1, sy1 = float(search_area["max_x"]), float(search_area["max_y"])
        rect = mpatches.Rectangle(
            (sx0, sy0), sx1 - sx0, sy1 - sy0,
            facecolor="none", edgecolor="#7C3AED", linestyle=":", linewidth=1.3, zorder=5
        )
        ax.add_patch(rect)

    # Trajectory curve (colored leg segments or clean continuous curve)
    if traj_pts is not None and len(traj_pts) > 1:
        # Color segments along trajectory for visual clarity similar to reference plot
        n_segs = max(1, len(waypoints) - 1)
        seg_cmap = plt.cm.viridis(np.linspace(0.1, 0.85, n_segs))
        chunk = max(1, len(traj_pts) // n_segs)
        for i in range(n_segs):
            start = i * chunk
            end = len(traj_pts) if i == n_segs - 1 else min(len(traj_pts), (i + 1) * chunk + 1)
            color = seg_cmap[i] if passed else "#DC2626"
            ax.plot(traj_pts[start:end, 0], traj_pts[start:end, 1], color=color, linewidth=1.9, zorder=7)
    elif len(waypoints) >= 2:
        wx = [float(w["x"]) for w in waypoints]
        wy = [float(w["y"]) for w in waypoints]
        ax.plot(wx, wy, color="#059669" if passed else "#DC2626", linewidth=1.9, zorder=7)

    # Waypoint dots + labels
    for idx, wp in enumerate(waypoints, 1):
        wx, wy = float(wp["x"]), float(wp["y"])
        ax.scatter([wx], [wy], color="#DC2626", s=22, zorder=9, edgecolors="white", linewidths=0.5)
        vx, vy = wx - 250.0, wy - 250.0
        norm = math.hypot(vx, vy) or 1.0
        dx = (vx / norm) * 16.0
        dy = (vy / norm) * 14.0
        ax.text(
            wx + dx, wy + dy, f"WP{idx}",
            fontsize=6.4, fontweight="bold", color="#0F1E36",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.78, edgecolor="none"),
            zorder=10,
        )

    traj_label = "Dubins" if "dubins" in traj_type else "B-Spline"
    ax.set_title(
        f"UAV {traj_label} Path Planning with Active No-Fly Zones\n"
        f"(Safety Buffer: {buffer_dist:.1f}m | Local Cartesian ENU Frame)",
        fontsize=7.6,
        fontweight="bold",
        color="#0F1E36",
        pad=7,
    )
    ax.set_xlabel("East X (meters)", fontsize=7, color="#334155")
    ax.set_ylabel("North Y (meters)", fontsize=7, color="#334155")
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 500)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(axis="both", labelsize=6.2, colors="#475569")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    plt.tight_layout(pad=0.6)
    fig.savefig(output_png, dpi=300)
    plt.close(fig)
    return output_png


def _draw_gradient_banner(c: canvas.Canvas, x: float, y: float, w: float, h: float) -> None:
    """Draws a subtle left-to-right light blue gradient banner bar."""
    steps = 28
    step_w = w / steps
    r1, g1, b1 = BANNER_START.red, BANNER_START.green, BANNER_START.blue
    r2, g2, b2 = BANNER_END.red, BANNER_END.green, BANNER_END.blue
    for i in range(steps):
        t = i / max(1, steps - 1)
        c.setFillColorRGB(r1 + (r2 - r1) * t, g1 + (g2 - g1) * t, b1 + (b2 - b1) * t)
        c.rect(x + i * step_w, y, step_w + 0.5, h, stroke=0, fill=1)


def _draw_section(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    width: float,
    heading: str,
    paragraphs: List[Tuple[str, str]],
    heading_style: ParagraphStyle,
    body_style: ParagraphStyle,
    bullet_style: ParagraphStyle,
    min_y: float = 20.0,
) -> float:
    """Draws a titled section with body or bulleted paragraphs. Returns updated y_top."""
    if y_top <= min_y + 18:
        return y_top

    h_para = Paragraph(escape(heading), heading_style)
    _, hh = h_para.wrap(width, max(10, y_top - min_y))
    h_para.drawOn(c, x, y_top - hh)
    cursor_y = y_top - hh - 3

    for kind, html_text in paragraphs:
        if cursor_y <= min_y + 8:
            break
        style = bullet_style if kind == "bullet" else body_style
        p = Paragraph(html_text, style)
        _, ph = p.wrap(width, max(10, cursor_y - min_y))
        if cursor_y - ph < min_y:
            break
        p.drawOn(c, x, cursor_y - ph)
        cursor_y -= ph + (2.0 if kind == "bullet" else 3.0)

    return cursor_y - 6.0


def _fmt_bullet(label: Optional[str], value: str) -> Tuple[str, str]:
    """Formats a bullet item with blue bullet dot and optional bold label."""
    bullet_dot = '<font color="#2563EB">&#8226;</font>&nbsp;'
    if label:
        return "bullet", f"{bullet_dot}<b>{escape(label)}:</b> {escape(value)}"
    return "bullet", f"{bullet_dot}{escape(value)}"


def _measure_bullets_height(
    bullets: List[Tuple[str, str]],
    width: float,
    bullet_style: ParagraphStyle,
    bullet_gap: float = 2.0,
) -> float:
    """Computes total vertical height needed to draw all bullets without clipping."""
    total = 0.0
    for idx, (_, html_text) in enumerate(bullets):
        p = Paragraph(html_text, bullet_style)
        _, ph = p.wrap(width, 2000.0)
        total += ph
        if idx < len(bullets) - 1:
            total += bullet_gap
    return total


def _format_attempt_bullet(rec: Dict[str, Any], max_chars: int) -> Tuple[str, str]:
    """Formats one iteration_history record into a compact PDF trace bullet."""
    att = rec.get("attempt")
    st = str(rec.get("status", "UNKNOWN")).upper()
    diag = rec.get("diagnosis") or {}
    rw = rec.get("rewrite") or {}
    if st == "PASS":
        return _fmt_bullet(
            f"Attempt {att} [PASS]",
            "All spatial, geofence, battery & coverage checks passed.",
        )
    raw_msg = rw.get("revision_summary") or diag.get("diagnosis_summary") or rec.get("error")
    msg = _truncate_text(_clean_text(raw_msg, "Recovered via parameter revision."), max_chars)
    return _fmt_bullet(f"Attempt {att} [{st}]", msg)


def _build_execution_trace_bullets(
    iteration_history: List[Dict[str, Any]],
    status_str: str,
    width: float,
    avail_h: float,
    head_style: ParagraphStyle,
    bullet_style: ParagraphStyle,
) -> List[Tuple[str, str]]:
    """
    Builds Closed-Loop Execution Trace bullets so all attempts fit cleanly when possible,
    and collapses middle failures when needed so the final/passing attempt is NEVER dropped.
    """
    if not iteration_history:
        return [_fmt_bullet(f"Attempt 1 [{status_str}]", "Single-pass simulation evaluation completed.")]

    h_para = Paragraph(escape("Multi-Agent Closed-Loop Execution Trace"), head_style)
    _, hh = h_para.wrap(width, max(10.0, avail_h))
    bullet_budget = max(24.0, avail_h - hh - 5.0)

    n = len(iteration_history)
    char_budgets = (180, 130, 100, 78, 60) if n <= 4 else (110, 88, 70, 56)
    for max_chars in char_budgets:
        bullets = [_format_attempt_bullet(rec, max_chars) for rec in iteration_history]
        if _measure_bullets_height(bullets, width, bullet_style) <= bullet_budget:
            return bullets

    # For longer traces (e.g., 7+ iterations), keep Attempt 1 and the final attempt(s),
    # collapsing middle failed attempts into a concise summary bullet.
    for keep_tail in (2, 1):
        if n <= keep_tail + 1:
            continue
        mid = iteration_history[1 : n - keep_tail]
        first_mid_att = mid[0].get("attempt", 2)
        last_mid_att = mid[-1].get("attempt", first_mid_att + len(mid) - 1)
        mid_fails = sum(1 for r in mid if str(r.get("status", "")).upper() != "PASS")
        last_mid_raw = (
            (mid[-1].get("rewrite") or {}).get("revision_summary")
            or (mid[-1].get("diagnosis") or {}).get("diagnosis_summary")
            or mid[-1].get("error")
        )
        mid_label = (
            f"Attempt {first_mid_att} [{mid_fails} FAIL]"
            if len(mid) == 1
            else f"Attempts {first_mid_att}-{last_mid_att} [{mid_fails} FAIL]"
        )
        for max_chars in (88, 62):
            mid_text = _truncate_text(
                f"{len(mid)} recovery step(s); latest: {_clean_text(last_mid_raw, 'constraints refined.')}",
                max_chars,
            )
            bullets = (
                [_format_attempt_bullet(iteration_history[0], max_chars)]
                + [_fmt_bullet(mid_label, mid_text)]
                + [_format_attempt_bullet(rec, max_chars) for rec in iteration_history[n - keep_tail :]]
            )
            if _measure_bullets_height(bullets, width, bullet_style) <= bullet_budget:
                return bullets

    # Extreme fallback: always show Attempt 1 + final attempt (or just final attempt if space < 30pt)
    fallback = [
        _format_attempt_bullet(iteration_history[0], 55),
        _format_attempt_bullet(iteration_history[-1], 80),
    ]
    if n == 1 or _measure_bullets_height(fallback, width, bullet_style) > bullet_budget:
        return [_format_attempt_bullet(iteration_history[-1], 80)]
    return fallback


def compile_mechanical_insight_pdf(
    pipeline_data: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """
    Compiles a 2-page landscape PDF report resembling the reference Autonomous UAV Flight
    & Mission Report layout, populated with Mechanical Insight Agent and simulation results.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Extract nested sections safely
    sc_id = pipeline_data.get("scenario_id")
    sc_title = _clean_text(pipeline_data.get("title"), "Autonomous UAV Mission")
    model_name = _clean_text(pipeline_data.get("model_name"), "gemma4:26b")
    raw_arch = pipeline_data.get("pipeline_architecture")
    if raw_arch:
        arch_norm = str(raw_arch).strip()
        if arch_norm.lower().replace("-", "_") == "emcp_sim":
            arch_label = "eMCP-SIM"
        elif arch_norm.lower().replace("-", "_") == "mcp_sim":
            arch_label = "MCP-SIM"
        else:
            arch_label = arch_norm
    elif any(
        k in pipeline_data
        for k in (
            "stage_1a_airspace_clarification",
            "stage_1b_vehicle_clarification",
            "stage_1c_mission_clarification",
            "stage_1d_synthesized_mission",
        )
    ) or "path_segments" in (pipeline_data.get("stage_2_simulation_parameters") or {}):
        arch_label = "eMCP-SIM"
    else:
        arch_label = "MCP-SIM"
    is_emcp = arch_label.lower().replace("-", "_") == "emcp_sim"
    raw_prompt = _clean_text(
        pipeline_data.get("raw_prompt") or pipeline_data.get("mission_input"),
        "Mission directive not recorded.",
    )
    total_iterations = pipeline_data.get("total_iterations", 1)
    exec_time_s = pipeline_data.get("execution_time_s")
    iteration_history = pipeline_data.get("iteration_history") or []

    stage1 = pipeline_data.get("stage_1_clarified_mission") or {}
    selected_uav = stage1.get("selected_uav") or {}
    op_limits = stage1.get("operational_constraints") or {}
    tech_spec = stage1.get("technical_mission_specification") or {}

    stage2 = pipeline_data.get("stage_2_simulation_parameters") or {}
    waypoints = stage2.get("waypoints") or []
    uav_spec = stage2.get("uav_spec") or {}
    sensor = stage2.get("sensor") or {}
    search_area = stage2.get("search_area") or {}

    stage3 = pipeline_data.get("stage_3_simulation_result") or {}
    passed = bool(stage3.get("passed", False))
    status_str = _clean_text(stage3.get("status"), "PASS" if passed else "FAIL").upper()
    duration_s = stage3.get("trajectory_duration_s")
    total_samples = stage3.get("total_samples")
    viz_path_str = stage3.get("visualization_path")
    report_summary = stage3.get("report_summary") or ""

    insight = pipeline_data.get("stage_4_mechanical_insight") or stage3.get("analysis") or {}
    exec_summary = _clean_text(insight.get("executive_summary"), "No executive summary generated.")
    clearance_txt = _clean_text(insight.get("clearance_analysis"), "Clearance telemetry nominal.")
    energy_txt = _clean_text(insight.get("energy_analysis"), "Battery reserves within nominal limits.")
    coverage_txt = _clean_text(insight.get("coverage_analysis"), "Sensor footprint satisfied mission bounds.")
    dynamics_txt = _clean_text(insight.get("flight_dynamics_insights"), "Smooth trajectory execution.")
    interpretable_txt = _clean_text(insight.get("interpretable_report"), exec_summary)
    root_causes = insight.get("root_causes") or []
    recommendations = insight.get("recommended_adjustments") or []

    # Generate 2D tactical sidebar map in a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        sidebar_map_png = Path(tmp_dir) / "sidebar_tactical_map.png"
        _generate_tactical_2d_map(stage2, passed=passed, output_png=sidebar_map_png)

        page_w, page_h = landscape(A4)  # 841.89 x 595.28 pt
        c = canvas.Canvas(str(out_file), pagesize=(page_w, page_h))
        c.setTitle(f"[{arch_label}] Autonomous UAV Flight & Mission Report - {sc_title}")
        c.setAuthor("ExtendedMCPSIM Mechanical Insight Agent")

        # =====================================================================
        # PAGE 1: EXECUTIVE MISSION & MECHANICAL INSIGHT REPORT (Matches ref.png)
        # =====================================================================
        sidebar_w = 212.0
        c.setFillColor(SIDEBAR_BG)
        c.rect(0, 0, sidebar_w, page_h, stroke=0, fill=1)
        c.setStrokeColor(DIVIDER_GRAY)
        c.setLineWidth(0.75)
        c.line(sidebar_w, 0, sidebar_w, page_h)

        # Sidebar Header
        c.setFillColor(NAVY_DARK)
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(16, page_h - 32, "INITIAL MISSION REQUEST")

        # Sidebar Prompt Card
        card_x = 14.0
        card_w = sidebar_w - 28.0
        prompt_label_style = ParagraphStyle(
            "PromptLabel",
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=11.0,
            textColor=BLUE_ACCENT,
        )
        prompt_body_style = ParagraphStyle(
            "PromptBody",
            fontName="Helvetica-Oblique",
            fontSize=8.0,
            leading=11.2,
            textColor=TEXT_DARK,
        )
        p_lbl = Paragraph("USER INPUT PROMPT:", prompt_label_style)
        p_txt = Paragraph(f'"{escape(_truncate_text(raw_prompt, 720))}"', prompt_body_style)
        _, lbl_h = p_lbl.wrap(card_w - 20, 40)
        _, txt_h = p_txt.wrap(card_w - 20, 290)
        card_h = lbl_h + txt_h + 24.0
        card_top = page_h - 46.0
        card_y = card_top - card_h

        c.setFillColor(colors.white)
        c.setStrokeColor(BORDER_GRAY)
        c.setLineWidth(0.75)
        c.roundRect(card_x, card_y, card_w, card_h, 5, stroke=1, fill=1)
        p_lbl.drawOn(c, card_x + 10, card_top - 10 - lbl_h)
        p_txt.drawOn(c, card_x + 10, card_top - 14 - lbl_h - txt_h)

        # Sidebar Bottom Map Frame
        map_box_size = card_w
        map_x = card_x
        map_y = 20.0
        c.setFillColor(colors.white)
        c.setStrokeColor(BORDER_GRAY)
        c.setLineWidth(0.75)
        c.rect(map_x, map_y, map_box_size, map_box_size, stroke=1, fill=1)
        c.drawImage(
            ImageReader(str(sidebar_map_png)),
            map_x + 2,
            map_y + 2,
            width=map_box_size - 4,
            height=map_box_size - 4,
            preserveAspectRatio=True,
            mask="auto",
        )

        # Right Main Content Area
        main_x = sidebar_w + 24.0
        main_w = page_w - main_x - 24.0

        c.setFillColor(NAVY_DARK)
        c.setFont("Helvetica-Bold", 17.0)
        c.drawString(main_x, page_h - 36, "Autonomous UAV Flight & Mission Report")

        c.setFillColor(TEXT_MUTED)
        c.setFont("Helvetica-Oblique", 10.0)
        subtitle_str = f"{arch_label} Multi-Agent Mechanical Insight & Flight Analytics"
        if sc_id is not None:
            subtitle_str += f"  |  Scenario #{sc_id}: {_truncate_text(sc_title, 52)}"
        c.drawString(main_x, page_h - 52, subtitle_str)

        # Status Pill (Top-Right)
        pill_w = 88.0
        pill_h = 18.0
        pill_x = page_w - 24.0 - pill_w
        pill_y = page_h - 40.0

        # Pipeline Architecture Pill (left of Status Pill)
        arch_pill_w = 98.0
        arch_pill_x = pill_x - 8.0 - arch_pill_w
        c.setFillColor(EMCP_BG if is_emcp else MCP_BG)
        c.setStrokeColor(EMCP_BORDER if is_emcp else MCP_BORDER)
        c.setLineWidth(0.9)
        c.roundRect(arch_pill_x, pill_y, arch_pill_w, pill_h, 4, stroke=1, fill=1)
        c.setFillColor(EMCP_TEXT if is_emcp else MCP_TEXT)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawCentredString(arch_pill_x + arch_pill_w / 2.0, pill_y + 5.5, f"PIPELINE: {arch_label}")

        c.setFillColor(PASS_BG if passed else FAIL_BG)
        c.setStrokeColor(PASS_BORDER if passed else FAIL_BORDER)
        c.setLineWidth(0.8)
        c.roundRect(pill_x, pill_y, pill_w, pill_h, 4, stroke=1, fill=1)
        c.setFillColor(PASS_TEXT if passed else FAIL_TEXT)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawCentredString(pill_x + pill_w / 2.0, pill_y + 5.5, f"RESULT: {status_str}")

        # Gradient Light-Blue Banner
        banner_h = 20.0
        banner_y = page_h - 80.0
        _draw_gradient_banner(c, main_x, banner_y, main_w, banner_h)
        c.setFillColor(BLUE_ACCENT)
        c.setFont("Helvetica-Bold", 8.8)
        c.drawString(
            main_x + 8,
            banner_y + 6.5,
            "Mission Request, Synthesis, Vehicle Specs, Airspace, Waypoints & Mechanical Insight",
        )

        # Two Sub-Columns on Page 1
        col_gap = 18.0
        col_w = (main_w - col_gap) / 2.0
        col1_x = main_x
        col2_x = main_x + col_w + col_gap
        cols_top_y = banner_y - 14.0
        page1_min_y = 24.0

        heading_style = ParagraphStyle(
            "SecHead",
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=13.0,
            textColor=NAVY_DARK,
        )
        body_style = ParagraphStyle(
            "SecBody",
            fontName="Helvetica",
            fontSize=8.0,
            leading=11.0,
            textColor=TEXT_DARK,
        )
        bullet_style = ParagraphStyle(
            "SecBullet",
            fontName="Helvetica",
            fontSize=7.9,
            leading=10.7,
            leftIndent=9,
            firstLineIndent=-9,
            textColor=TEXT_DARK,
        )

        # --- Sub-Column 1 Content ---
        mission_type = _clean_text(tech_spec.get("mission_type"), "Tactical UAV Mission")
        pattern = _clean_text(tech_spec.get("recommended_flight_pattern"), "Survey Pattern")
        traj_label = _clean_text(stage2.get("trajectory_type"), "bspline").upper()
        alt_m = tech_spec.get("target_operational_altitude_m")
        speed_mps = op_limits.get("nominal_cruising_speed_mps")
        turn_m = op_limits.get("min_turning_radius_m")
        wind_kt = op_limits.get("max_operating_wind_knots")
        search_name = _clean_text(search_area.get("name"), "Target Sector")
        min_cov = search_area.get("min_coverage_area")

        y1 = _draw_section(
            c, col1_x, cols_top_y, col_w,
            "Executive Summary",
            [("body", escape(_truncate_text(exec_summary, 340)))],
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        rationale_bullets = [
            _fmt_bullet("Mission Classification", mission_type),
            _fmt_bullet("Flight Pattern", f"{pattern} ({traj_label} trajectory)"),
            _fmt_bullet(
                "Tactical Justification",
                _truncate_text(_clean_text(stage1.get("clarified_technical_prompt"), sc_title), 240),
            ),
            _fmt_bullet(
                "Target Zone",
                f"{search_name}" + (f" (Min Coverage: {float(min_cov):,.0f} m²)" if min_cov else ""),
            ),
        ]
        y1 = _draw_section(
            c, col1_x, y1, col_w,
            "Mission Planning Rationale",
            rationale_bullets,
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        plat_name = _clean_text(selected_uav.get("platform_name") or uav_spec.get("name"), "Selected UAV")
        plat_grp = selected_uav.get("group")
        plat_display = f"{plat_name} ({plat_grp})" if plat_grp else plat_name
        sel_rationale = _truncate_text(_clean_text(selected_uav.get("selection_rationale"), "Matched mission envelope."), 300)
        cap_wh = uav_spec.get("capacity_wh")
        pwr_w = uav_spec.get("power_consumption_watts")
        res_r = uav_spec.get("reserve_ratio")
        energy_str = (
            f"{float(cap_wh):.1f} Wh | {float(pwr_w):.0f} W | {float(res_r)*100:.0f}% reserve"
            if cap_wh is not None and pwr_w is not None and res_r is not None
            else _clean_text(op_limits.get("energy_type"), "Nominal")
        )
        speed_str = (
            f"{float(speed_mps):.1f} m/s ({float(speed_mps)*2.23694:.1f} mph)"
            if speed_mps is not None else "Nominal"
        )

        vehicle_bullets = [
            _fmt_bullet("Selected Platform", plat_display),
            _fmt_bullet("Selection Rationale", sel_rationale),
            _fmt_bullet("Min Turning Radius", f"{float(turn_m):.1f} m" if turn_m is not None else "Nominal"),
            _fmt_bullet("Cruising Speed", speed_str),
            _fmt_bullet("Propulsion & Battery", energy_str),
        ]
        y1 = _draw_section(
            c, col1_x, y1, col_w,
            "Vehicle Specifications",
            vehicle_bullets,
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        airspace_bullets = [
            _fmt_bullet("No-Fly Zones & Obstacles", "NFZ-Alpha [180-260, 260-340]m, Comm Tower (45m), Cargo Term. (28m)"),
            _fmt_bullet("Clearance Analysis", _truncate_text(clearance_txt, 280)),
            _fmt_bullet(
                "Wind & Geofence Envelope",
                f"Wind limit {wind_kt} kt | Geofence X/Y:[20,480]m, Z:[20,100]m"
                + (f" | Target Alt: {float(alt_m):.1f}m" if alt_m is not None else ""),
            ),
        ]
        _draw_section(
            c, col1_x, y1, col_w,
            "Airspace & Environmental Rationale",
            airspace_bullets,
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        # --- Sub-Column 2 Content ---
        wp_bullets: List[Tuple[str, str]] = []
        max_wps_page1 = 10
        for idx, wp in enumerate(waypoints[:max_wps_page1], 1):
            wx, wy, wz = float(wp.get("x", 0)), float(wp.get("y", 0)), float(wp.get("z", 0))
            hdg = float(wp.get("heading_deg", 0))
            vel = float(wp.get("velocity", 0))
            wp_bullets.append(_fmt_bullet(
                None,
                f"WP{idx}: ({wx:.1f}, {wy:.1f}, {wz:.1f}) m -- Hdg {hdg:.1f} deg | {vel:.1f} m/s",
            ))
        if len(waypoints) > max_wps_page1:
            wp_bullets.append(_fmt_bullet(None, f"... and {len(waypoints) - max_wps_page1} additional waypoints."))
        if not wp_bullets:
            wp_bullets.append(_fmt_bullet(None, "No waypoints recorded."))

        y2 = _draw_section(
            c, col2_x, cols_top_y, col_w,
            "Flight Path Waypoints",
            wp_bullets,
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        wf_bullets = [
            _fmt_bullet("Pipeline Architecture", f"{arch_label} (Model: {model_name})"),
            _fmt_bullet(
                "Simulation Feasibility",
                f"{status_str} (Duration: {duration_s}s, Samples: {total_samples})"
                if duration_s is not None else status_str,
            ),
            _fmt_bullet("Workflow Iterations", f"{total_iterations} (closed-loop error recovery)"),
            _fmt_bullet(
                "Execution Time",
                f"{float(exec_time_s):.2f} seconds" if exec_time_s is not None else "Recorded in log",
            ),
            _fmt_bullet(
                "Optical Sensor",
                f"{_clean_text(sensor.get('name'), 'EO/IR')} (FOV: {sensor.get('fov_degrees', 'N/A')} deg)",
            ),
        ]
        y2 = _draw_section(
            c, col2_x, y2, col_w,
            "Workflow & Simulation Execution Metrics",
            wf_bullets,
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        insight_bullets = [
            _fmt_bullet("Propulsion & Energy", _truncate_text(energy_txt, 260)),
            _fmt_bullet("Sensor Coverage", _truncate_text(coverage_txt, 260)),
            _fmt_bullet("Flight Dynamics", _truncate_text(dynamics_txt, 240)),
        ]
        if root_causes:
            insight_bullets.append(_fmt_bullet("Root Causes", _truncate_text("; ".join(str(r).rstrip(" .") for r in root_causes), 180)))
        if recommendations:
            insight_bullets.append(_fmt_bullet("Recommendations", _truncate_text("; ".join(str(r).rstrip(" .") for r in recommendations), 240)))

        _draw_section(
            c, col2_x, y2, col_w,
            "Mechanical Insight Engineering Summary",
            insight_bullets,
            heading_style, body_style, bullet_style, min_y=page1_min_y,
        )

        # Page 1 Footer
        c.setFillColor(TEXT_MUTED)
        c.setFont("Helvetica", 7.2)
        c.drawString(
            main_x, 10,
            f"ExtendedMCPSIM ({arch_label}) Mechanical Insight Agent  |  Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Page 1 of 2",
        )

        # =====================================================================
        # PAGE 2: TELEMETRY MULTI-PANEL DIAGNOSTICS & FULL ENGINEERING REPORT
        # =====================================================================
        c.showPage()

        # Subtle left accent strip matching Page 1 theme
        c.setFillColor(SIDEBAR_BG)
        c.rect(0, 0, 18.0, page_h, stroke=0, fill=1)
        c.setFillColor(BLUE_ACCENT)
        c.rect(0, 0, 5.0, page_h, stroke=0, fill=1)

        p2_x = 34.0
        p2_w = page_w - p2_x - 24.0

        c.setFillColor(NAVY_DARK)
        c.setFont("Helvetica-Bold", 17.0)
        c.drawString(p2_x, page_h - 34, "Mechanical Insight Telemetry & Engineering Appendix")

        # Page 2 Pipeline Architecture Badge (Top-Right)
        p2_arch_w = 104.0
        p2_arch_h = 18.0
        p2_arch_x = page_w - 24.0 - p2_arch_w
        p2_arch_y = page_h - 40.0
        c.setFillColor(EMCP_BG if is_emcp else MCP_BG)
        c.setStrokeColor(EMCP_BORDER if is_emcp else MCP_BORDER)
        c.setLineWidth(0.9)
        c.roundRect(p2_arch_x, p2_arch_y, p2_arch_w, p2_arch_h, 4, stroke=1, fill=1)
        c.setFillColor(EMCP_TEXT if is_emcp else MCP_TEXT)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawCentredString(p2_arch_x + p2_arch_w / 2.0, p2_arch_y + 5.5, f"PIPELINE: {arch_label}")

        c.setFillColor(TEXT_MUTED)
        c.setFont("Helvetica-Oblique", 9.5)
        c.drawString(
            p2_x, page_h - 49,
            f"3D Spatial Clearance, Propulsion Energy, Optical Sensor Coverage & Full Interpretable Narrative  |  {plat_display}",
        )

        # Banner
        p2_banner_y = page_h - 74.0
        _draw_gradient_banner(c, p2_x, p2_banner_y, p2_w, 18.0)
        c.setFillColor(BLUE_ACCENT)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(
            p2_x + 8,
            p2_banner_y + 5.5,
            "High-Fidelity Simulation Charts, Quantitative Verification Matrix & Actionable Insights",
        )

        # Top Area: 4-Panel Visualization Chart (Left) + Verification Matrix & Recovery (Right)
        top_section_top = p2_banner_y - 10.0
        chart_area_h = 278.0
        chart_area_w = 370.0
        chart_y = top_section_top - chart_area_h

        c.setFillColor(colors.white)
        c.setStrokeColor(BORDER_GRAY)
        c.setLineWidth(0.75)
        c.rect(p2_x, chart_y, chart_area_w, chart_area_h, stroke=1, fill=1)

        if viz_path_str and Path(viz_path_str).exists():
            c.drawImage(
                ImageReader(str(viz_path_str)),
                p2_x + 4,
                chart_y + 4,
                width=chart_area_w - 8,
                height=chart_area_h - 8,
                preserveAspectRatio=True,
                anchor="c",
                mask="auto",
            )
        else:
            c.setFillColor(TEXT_MUTED)
            c.setFont("Helvetica-Oblique", 9.0)
            c.drawCentredString(
                p2_x + chart_area_w / 2.0,
                chart_y + chart_area_h / 2.0,
                "4-panel simulation visualization not saved for this run.",
            )

        # Right side of top section: Feasibility Verification Table + Recovery History
        right_x = p2_x + chart_area_w + 18.0
        right_w = p2_x + p2_w - right_x

        p2_head_style = ParagraphStyle(
            "P2Head",
            fontName="Helvetica-Bold",
            fontSize=10.0,
            leading=12.5,
            textColor=NAVY_DARK,
        )
        p2_body_style = ParagraphStyle(
            "P2Body",
            fontName="Helvetica",
            fontSize=8.0,
            leading=11.0,
            textColor=TEXT_DARK,
        )
        p2_bullet_style = ParagraphStyle(
            "P2Bullet",
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.6,
            leftIndent=9,
            firstLineIndent=-9,
            textColor=TEXT_DARK,
        )

        # Feasibility Verification Matrix Table
        tbl_title = Paragraph("Quantitative Verification Matrix", p2_head_style)
        _, th = tbl_title.wrap(right_w, 30)
        tbl_title.drawOn(c, right_x, top_section_top - th)
        tbl_cursor_y = top_section_top - th - 5

        parsed_rows = _parse_report_summary(report_summary)
        cell_style = ParagraphStyle("TblCell", fontName="Helvetica", fontSize=7.4, leading=9.5, textColor=TEXT_DARK)
        cell_bold = ParagraphStyle("TblBold", fontName="Helvetica-Bold", fontSize=7.4, leading=9.5, textColor=NAVY_DARK)
        hdr_style = ParagraphStyle("TblHdr", fontName="Helvetica-Bold", fontSize=7.6, leading=9.5, textColor=colors.white)

        table_data = [[
            Paragraph("Verification Domain", hdr_style),
            Paragraph("Status", hdr_style),
            Paragraph("Measured Telemetry", hdr_style),
            Paragraph("Target / Margin", hdr_style),
        ]]
        if parsed_rows:
            for domain, st, measured, target in parsed_rows:
                st_color = "#166534" if st == "PASS" else "#991B1B"
                table_data.append([
                    Paragraph(escape(domain), cell_bold),
                    Paragraph(f'<font color="{st_color}"><b>{escape(st)}</b></font>', cell_style),
                    Paragraph(escape(measured), cell_style),
                    Paragraph(escape(target), cell_style),
                ])
        else:
            table_data.append([
                Paragraph("Overall Feasibility", cell_bold),
                Paragraph(f"<b>{escape(status_str)}</b>", cell_style),
                Paragraph(f"Duration: {duration_s}s | Samples: {total_samples}", cell_style),
                Paragraph("All checks evaluated", cell_style),
            ])

        tbl = Table(
            table_data,
            colWidths=[right_w * 0.25, right_w * 0.12, right_w * 0.34, right_w * 0.29],
        )
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE_ACCENT),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TABLE_ALT_BG]),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        _, tbl_h = tbl.wrapOn(c, right_w, 160)
        tbl.drawOn(c, right_x, tbl_cursor_y - tbl_h)
        tbl_cursor_y -= tbl_h + 12.0

        # Iteration / Recovery Trace
        p2_trace_style = ParagraphStyle(
            "P2TraceBullet",
            fontName="Helvetica",
            fontSize=7.4,
            leading=9.8,
            leftIndent=8,
            firstLineIndent=-8,
            textColor=TEXT_DARK,
        )
        iter_bullets = _build_execution_trace_bullets(
            iteration_history=iteration_history,
            status_str=status_str,
            width=right_w,
            avail_h=max(30.0, tbl_cursor_y - chart_y),
            head_style=p2_head_style,
            bullet_style=p2_trace_style,
        )

        _draw_section(
            c, right_x, tbl_cursor_y, right_w,
            "Multi-Agent Closed-Loop Execution Trace",
            iter_bullets,
            p2_head_style, p2_body_style, p2_trace_style, min_y=chart_y,
        )

        # Bottom Area of Page 2: Full Narrative (Left) + Engineering Recommendations (Right)
        bottom_top_y = chart_y - 14.0
        bot_col_w = (p2_w - 18.0) / 2.0

        narrative_paras = [
            ("body", escape(_truncate_text(interpretable_txt, 950))),
            _fmt_bullet("Clearance Details", _truncate_text(clearance_txt, 420)),
            _fmt_bullet("Energy Details", _truncate_text(energy_txt, 420)),
        ]
        _draw_section(
            c, p2_x, bottom_top_y, bot_col_w,
            "Full Interpretable Mechanical Insight Narrative",
            narrative_paras,
            p2_head_style, p2_body_style, p2_bullet_style, min_y=24.0,
        )

        rec_paras: List[Tuple[str, str]] = [
            _fmt_bullet("Coverage Assessment", _truncate_text(coverage_txt, 380)),
            _fmt_bullet("Flight Dynamics", _truncate_text(dynamics_txt, 380)),
        ]
        if root_causes:
            for rc in root_causes[:3]:
                rec_paras.append(_fmt_bullet("Root Cause", _truncate_text(str(rc), 180)))
        if recommendations:
            for rec in recommendations[:4]:
                rec_paras.append(_fmt_bullet("Recommendation", _truncate_text(str(rec), 260)))
        else:
            rec_paras.append(_fmt_bullet("Recommendation", "Configuration cleared for operational deployment within stated envelopes."))

        _draw_section(
            c, p2_x + bot_col_w + 18.0, bottom_top_y, bot_col_w,
            "Engineering Recommendations & Flight Dynamics",
            rec_paras,
            p2_head_style, p2_body_style, p2_bullet_style, min_y=24.0,
        )

        # Page 2 Footer
        c.setFillColor(TEXT_MUTED)
        c.setFont("Helvetica", 7.2)
        c.drawString(
            p2_x, 10,
            f"ExtendedMCPSIM ({arch_label}) Mechanical Insight Agent  |  Model: {model_name}  |  Page 2 of 2",
        )

        c.save()

    return out_file
