"""Visualization utilities for 3D UAV trajectories, terrain, obstacles, clearance, battery, and sensor coverage."""

from __future__ import annotations
from typing import Optional, List, Tuple, Union
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend for robust rendering and saving
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from shapely.geometry import Polygon, MultiPolygon

from uav_sim.models import (
    Waypoint, Terrain, RasterDEM, ExtrudedBuilding,
    NoFlyZone, OperationalVolume, UAVSpecification,
    OpticalSensor, SearchArea
)
from uav_sim.trajectory import Trajectory
from uav_sim.checker import FeasibilityReport


def plot_simulation_3d(
    trajectory: Trajectory,
    waypoints: List[Waypoint],
    terrain: Optional[Terrain] = None,
    obstacles: Optional[List] = None,
    geofence: Optional[OperationalVolume] = None,
    report: Optional[FeasibilityReport] = None,
    uav_spec: Optional[UAVSpecification] = None,
    sensor: Optional[OpticalSensor] = None,
    search_area: Optional[SearchArea] = None,
    save_path: Optional[str] = None,
    title: str = "UAV Flight Simulation - Mission Feasibility Check"
) -> plt.Figure:
    """Renders a comprehensive multi-panel visualization.

    Panels include:
      - 3D Flight Scene (terrain, buildings, NFZ, geofence, waypoints, trajectory, search area)
      - Spatial Clearance Profile vs. Mission Time
      - Battery State of Charge (SoC %) & Power Consumption Profile
      - 2D Optical Sensor Ground Coverage Map & Search Area Overlay
    """
    has_energy = report is not None and report.energy is not None and report.energy.time_series is not None
    has_coverage = report is not None and report.coverage is not None

    if has_energy and has_coverage:
        fig = plt.figure(figsize=(18, 14))
        ax3d = fig.add_subplot(2, 2, 1, projection='3d')
        ax_clearance = fig.add_subplot(2, 2, 2)
        ax_energy = fig.add_subplot(2, 2, 3)
        ax_coverage = fig.add_subplot(2, 2, 4)
    elif has_energy:
        fig = plt.figure(figsize=(21, 7))
        ax3d = fig.add_subplot(1, 3, 1, projection='3d')
        ax_clearance = fig.add_subplot(1, 3, 2)
        ax_energy = fig.add_subplot(1, 3, 3)
        ax_coverage = None
    elif has_coverage:
        fig = plt.figure(figsize=(21, 7))
        ax3d = fig.add_subplot(1, 3, 1, projection='3d')
        ax_clearance = fig.add_subplot(1, 3, 2)
        ax_energy = None
        ax_coverage = fig.add_subplot(1, 3, 3)
    else:
        fig = plt.figure(figsize=(16, 8))
        ax3d = fig.add_subplot(1, 2, 1, projection='3d')
        ax_clearance = fig.add_subplot(1, 2, 2)
        ax_energy = None
        ax_coverage = None

    ax3d.set_title(title, fontsize=11, fontweight='bold')

    # 1. Plot Terrain if RasterDEM
    if isinstance(terrain, RasterDEM):
        stride = max(1, len(terrain.x_grid) // 30)
        X, Y = np.meshgrid(terrain.x_grid[::stride], terrain.y_grid[::stride], indexing='ij')
        Z = terrain.elevation_grid[::stride, ::stride]
        ax3d.plot_surface(X, Y, Z, cmap='terrain', alpha=0.45, edgecolor='none', zorder=1)

    # 2. Plot Obstacles
    if obstacles:
        for obs in obstacles:
            if isinstance(obs, ExtrudedBuilding):
                _draw_extruded_polygon(
                    ax3d, obs.polygon, obs.base_altitude, obs.top_altitude,
                    facecolor='darkgray', edgecolor='black', alpha=0.7, label=obs.name
                )
            elif isinstance(obs, NoFlyZone):
                z_min = max(obs.min_altitude, 0.0) if np.isfinite(obs.min_altitude) else 0.0
                z_max = min(obs.max_altitude, 150.0) if np.isfinite(obs.max_altitude) else 150.0
                _draw_extruded_polygon(
                    ax3d, obs.polygon, z_min, z_max,
                    facecolor='red', edgecolor='darkred', alpha=0.25, label=obs.name
                )

    # 3. Plot Geofence
    if geofence:
        _draw_extruded_polygon(
            ax3d, geofence.boundary_polygon, geofence.min_altitude, geofence.max_altitude,
            facecolor='cyan', edgecolor='blue', alpha=0.08, label="Geofence"
        )

    # 4. Plot Search Area footprint outline in 3D ground plane if specified
    if search_area:
        sx, sy = search_area.boundary_polygon.exterior.xy
        sz = np.zeros(len(sx))
        if terrain:
            sz = [terrain.get_elevation(x, y) + 0.5 for x, y in zip(sx, sy)]
        ax3d.plot(sx, sy, sz, color='purple', linestyle='--', linewidth=2.0, label="Search Area Boundary")

    # 5. Plot Waypoints
    wp_pos = np.array([w.position for w in waypoints])
    ax3d.scatter(wp_pos[:, 0], wp_pos[:, 1], wp_pos[:, 2], color='blue', s=60, marker='o', label="Waypoints", zorder=10)
    for i, w in enumerate(waypoints):
        ax3d.text(w.x + 2, w.y + 2, w.z + 2, f"W{i}", fontsize=9, fontweight='bold', color='navy')
        arrow_len = 10.0
        dx = arrow_len * np.cos(w.heading)
        dy = arrow_len * np.sin(w.heading)
        ax3d.quiver(w.x, w.y, w.z, dx, dy, 0, color='darkblue', arrow_length_ratio=0.3, linewidth=1.5)

    # 6. Plot Continuous Trajectory
    samples = trajectory.sample_temporal(dt=0.05)
    traj_pts = np.array([s.position for s in samples])
    traj_color = 'green' if (report is None or report.passed) else 'crimson'
    traj_label = f"Trajectory ({'PASS' if report is None or report.passed else 'FAIL'})"
    ax3d.plot(traj_pts[:, 0], traj_pts[:, 1], traj_pts[:, 2], color=traj_color, linewidth=2.5, label=traj_label, zorder=8)

    # 7. Mark Violations if present
    if report and not report.passed:
        all_violations = (
            report.clearance.violations
            + (report.geofence.violations if report.geofence else [])
            + (report.energy.violations if report.energy else [])
            + getattr(report, "coverage_violations", [])
        )
        if all_violations:
            viol_pts = np.array([v.position for v in all_violations if len(v.position) == 3])
            if len(viol_pts) > 0:
                ax3d.scatter(viol_pts[:, 0], viol_pts[:, 1], viol_pts[:, 2], color='red', marker='X', s=80, label="Violation Alert", zorder=12)

    ax3d.set_xlabel('X (m)')
    ax3d.set_ylabel('Y (m)')
    ax3d.set_zlabel('Altitude Z (m)')
    ax3d.grid(True, linestyle='--', alpha=0.4)

    # --- Panel 2: Clearance & Distance Profiles vs Time ---
    ax_clearance.set_title("Obstacle & Terrain Clearance Profile", fontsize=11, fontweight='bold')

    if report and report.clearance.time_series:
        ts = report.clearance.time_series
        t_arr = ts["t"]
        min_d = ts["min_distance"]
        terr_d = ts["terrain_distance"]
        obs_d = ts["obstacle_distance"]
        buf = report.clearance.buffer_distance

        ax_clearance.plot(t_arr, min_d, label="Min Overall Clearance", color='black', linewidth=2)
        ax_clearance.plot(t_arr, terr_d, label="Terrain Clearance", color='green', linestyle='--', alpha=0.7)
        ax_clearance.plot(t_arr, obs_d, label="Obstacle Clearance", color='orange', linestyle=':', alpha=0.8)
        ax_clearance.axhline(buf, color='red', linestyle='--', linewidth=1.5, label=f"Buffer Distance ({buf:.1f}m)")

        ax_clearance.fill_between(t_arr, 0, min_d, where=(min_d < buf), color='red', alpha=0.25, label="Clearance Breach")

        ax_clearance.set_xlabel("Time t (seconds)")
        ax_clearance.set_ylabel("Clearance Distance (meters)")
        finite_d = min_d[np.isfinite(min_d)]
        top_y = max(buf * 2.5, np.percentile(finite_d, 95) if len(finite_d) else buf * 2)
        ax_clearance.set_ylim(bottom=0.0, top=top_y)
        ax_clearance.grid(True, linestyle='--', alpha=0.6)
        ax_clearance.legend(loc='best', fontsize=8)

    # --- Panel 3: Battery Energy & State of Charge (SoC) Profile ---
    if ax_energy is not None and report and report.energy:
        ts_e = report.energy.time_series
        t_arr = ts_e["t"]
        soc = ts_e["soc_percent"]
        p_w = ts_e["power_w"]
        reserve_pct = report.energy.reserve_ratio_target * 100.0

        status_lbl = "PASS" if report.energy.passed else "FAIL"
        ax_energy.set_title(f"Propulsion & Battery Profile [{status_lbl}]", fontsize=11, fontweight='bold')

        line_soc = ax_energy.plot(t_arr, soc, color='royalblue', linewidth=2.5, label="Battery SoC (%)")[0]
        ax_energy.axhline(reserve_pct, color='darkorange', linestyle='--', linewidth=1.5, label=f"Reserve Limit ({reserve_pct:.0f}%)")
        ax_energy.fill_between(t_arr, 0, soc, where=(soc < reserve_pct), color='red', alpha=0.25, label="Reserve Breach / Depleted")

        ax_energy.set_xlabel("Time t (seconds)")
        ax_energy.set_ylabel("State of Charge SoC (%)", color='royalblue')
        ax_energy.set_ylim(bottom=0.0, top=105.0)
        ax_energy.tick_params(axis='y', labelcolor='royalblue')
        ax_energy.grid(True, linestyle='--', alpha=0.6)

        ax_power = ax_energy.twinx()
        line_pwr = ax_power.plot(t_arr, p_w, color='gray', linestyle=':', alpha=0.7, label="Power Draw (W)")[0]
        ax_power.set_ylabel("Power Draw (Watts)", color='dimgray')
        ax_power.tick_params(axis='y', labelcolor='dimgray')
        ax_power.set_ylim(bottom=0.0, top=max(10.0, np.max(p_w) * 1.3 if len(p_w) else 100.0))

        lines = [line_soc, line_pwr]
        labels = [l.get_label() for l in lines]
        ax_energy.legend(lines, labels, loc='lower left', fontsize=8)

    # --- Panel 4: Optical Sensor Ground Coverage Map ---
    if ax_coverage is not None and report and report.coverage:
        cov = report.coverage
        status_cov = "PASS" if cov.passed else "FAIL"

        if cov.search_area_m2 > 0:
            title_cov = (
                f"Sensor Coverage: {cov.coverage_percentage:.1f}% "
                f"[Min Pass: {cov.min_passing_percentage:.1f}%] [{status_cov}]"
            )
        else:
            title_cov = f"Sensor Ground Footprint [{status_cov}]"
        ax_coverage.set_title(title_cov, fontsize=10, fontweight='bold')

        # Draw Search Area if specified
        if search_area:
            _draw_2d_polygon(
                ax_coverage, search_area.boundary_polygon,
                facecolor='lightyellow', edgecolor='purple', linewidth=2.0, alpha=0.4,
                label=f"Search Area ({search_area.area_m2:,.0f} m², Min Pass: {search_area.min_coverage_percentage:.1f}%)"
            )

        # Draw Covered Swath
        if not cov.covered_polygon.is_empty:
            _draw_2d_polygon(
                ax_coverage, cov.covered_polygon,
                facecolor='forestgreen', edgecolor='darkgreen', linewidth=1.0, alpha=0.45,
                label=f"Surveyed Footprint ({cov.total_terrain_covered_m2:,.0f} m²)"
            )

        # Draw Uncovered Search Area Gaps if present
        if cov.uncovered_polygon is not None and not cov.uncovered_polygon.is_empty:
            _draw_2d_polygon(
                ax_coverage, cov.uncovered_polygon,
                facecolor='crimson', edgecolor='red', linewidth=1.0, alpha=0.35,
                label="Uncovered Search Zone"
            )

        # Plot 2D flight ground track
        ax_coverage.plot(traj_pts[:, 0], traj_pts[:, 1], color='navy', linestyle='-', linewidth=1.5, label="UAV Flight Path")
        ax_coverage.scatter(wp_pos[:, 0], wp_pos[:, 1], color='blue', s=40, zorder=5)

        ax_coverage.set_xlabel("X (meters)")
        ax_coverage.set_ylabel("Y (meters)")
        ax_coverage.grid(True, linestyle='--', alpha=0.5)
        ax_coverage.legend(loc='best', fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')

    return fig


def _draw_2d_polygon(ax, geom: Union[Polygon, MultiPolygon], facecolor: str, edgecolor: str, linewidth: float, alpha: float, label: str):
    """Draws 2D Shapely Polygon or MultiPolygon on a matplotlib 2D axes."""
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:
        return

    first = True
    for p in polys:
        if p.is_empty:
            continue
        x, y = p.exterior.xy
        lbl = label if first else None
        ax.fill(x, y, facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, alpha=alpha, label=lbl)
        first = False


def _draw_extruded_polygon(ax3d, polygon: Polygon, z_base: float, z_top: float, facecolor: str, edgecolor: str, alpha: float, label: str):
    """Draws a 3D extruded prism for polygon footprints in matplotlib 3D."""
    coords = list(polygon.exterior.coords)
    n = len(coords) - 1

    faces = []
    base_pts = [(x, y, z_base) for x, y in coords[:-1]]
    faces.append(base_pts)

    top_pts = [(x, y, z_top) for x, y in coords[:-1]]
    faces.append(top_pts)

    for i in range(n):
        x1, y1 = coords[i]
        x2, y2 = coords[i+1]
        side = [
            (x1, y1, z_base),
            (x2, y2, z_base),
            (x2, y2, z_top),
            (x1, y1, z_top)
        ]
        faces.append(side)

    poly3d = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor, alpha=alpha, linewidths=0.5)
    ax3d.add_collection3d(poly3d)
