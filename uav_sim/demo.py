"""End-to-end Demonstration of the UAV Flight Clearance, Feasibility, Energy, and Optical Coverage Simulation."""

import os
import numpy as np
from PIL import report
from shapely.geometry import Polygon

from uav_sim import (
    Waypoint,
    UAVSpecification,
    OpticalSensor,
    SearchArea,
    RasterDEM,
    ExtrudedBuilding,
    NoFlyZone,
    OperationalVolume,
    UAVSimulation,
)


def create_sample_environment():
    """Builds a realistic 3D simulation environment with DEM terrain, buildings, NFZ, and geofence."""
    # 1. Digital Elevation Model (DEM): 500m x 500m area with rolling terrain
    x_grid = np.linspace(0, 500, 51)
    y_grid = np.linspace(0, 500, 51)
    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    elevation_grid = 15.0 + 8.0 * np.sin(X / 60.0) * np.cos(Y / 70.0) + 12.0 * np.exp(-((X - 350)**2 + (Y - 350)**2) / 10000.0)
    dem = RasterDEM(x_grid, y_grid, elevation_grid)

    # 2. Extruded Buildings (urban structures)
    bldg1 = ExtrudedBuilding(
        footprint=[(130, 130), (170, 130), (170, 170), (130, 170)],
        base_altitude=0.0,
        top_altitude=45.0,
        name="Communication Tower"
    )

    bldg2 = ExtrudedBuilding(
        footprint=[(280, 150), (340, 150), (340, 210), (280, 210)],
        base_altitude=0.0,
        top_altitude=28.0,
        name="Cargo Terminal"
    )

    # 3. No-Fly Zone (NFZ) Bounding Polyhedron
    nfz = NoFlyZone(
        boundary=[(180, 260), (260, 260), (260, 340), (180, 340)],
        min_altitude=0.0,
        max_altitude=120.0,
        name="NFZ-Alpha (Sensitive Facility)"
    )

    # 4. Operational Volume (Geofence)
    geofence = OperationalVolume(
        boundary_polygon=Polygon([(20, 20), (480, 20), (480, 480), (20, 480)]),
        min_altitude=20.0,
        max_altitude=100.0,
        name="Operational Perimeter"
    )

    return dem, [bldg1, bldg2, nfz], geofence


def get_environment_constraints(dem=None, obstacles=None, geofence=None) -> dict:
    """Returns structured 3D simulation environment bounds, obstacles, NFZs, and physical kinematics."""
    if dem is None or obstacles is None or geofence is None:
        dem, obstacles, geofence = create_sample_environment()

    gx_min, gy_min, gx_max, gy_max = geofence.boundary_polygon.bounds
    buildings = []
    no_fly_zones = []
    for obs in obstacles:
        ox_min, oy_min, ox_max, oy_max = obs.polygon.bounds
        entry = {
            "name": obs.name,
            "x_bounds_m": [float(ox_min), float(ox_max)],
            "y_bounds_m": [float(oy_min), float(oy_max)],
            "footprint_area_m2": round(float(obs.polygon.area), 2),
        }
        if isinstance(obs, NoFlyZone):
            entry["min_altitude_m"] = float(obs.min_altitude)
            entry["max_altitude_m"] = float(obs.max_altitude)
            no_fly_zones.append(entry)
        elif isinstance(obs, ExtrudedBuilding):
            entry["base_altitude_m"] = float(obs.base_altitude)
            entry["top_altitude_m"] = float(obs.top_altitude)
            buildings.append(entry)

    return {
        "arena_size_m": {
            "x_bounds_m": [float(dem.x_grid.min()), float(dem.x_grid.max())],
            "y_bounds_m": [float(dem.y_grid.min()), float(dem.y_grid.max())],
        },
        "terrain_elevation_m": {
            "min": round(float(dem.elevation_grid.min()), 2),
            "mean": round(float(dem.elevation_grid.mean()), 2),
            "max": round(float(dem.elevation_grid.max()), 2),
        },
        "geofence": {
            "name": geofence.name,
            "x_bounds_m": [float(gx_min), float(gx_max)],
            "y_bounds_m": [float(gy_min), float(gy_max)],
            "min_altitude_m": float(geofence.min_altitude),
            "max_altitude_m": float(geofence.max_altitude),
        },
        "buildings": buildings,
        "no_fly_zones": no_fly_zones,
        "supported_trajectory_types": ["bspline", "dubins"],
        "coordinate_and_heading_conventions": {
            "frame": "Local 3D Cartesian (meters): +X = East, +Y = North, +Z = Altitude MSL.",
            "heading_deg": (
                "Mathematical Cartesian angle atan2(dy, dx) in degrees: "
                "0.0 = +X (East), 90.0 = +Y (North), 180.0 / -180.0 = -X (West), -90.0 / 270.0 = -Y (South). "
                "NOT compass bearing (where 0 = North)."
            ),
        },
        "trajectory_kinematics": {
            "dubins": {
                "parameter": "trajectory_params.min_turn_radius R (meters; defaults to 25.0m in simulator if omitted).",
                "turn_geometry": (
                    "A 180-deg U-turn of radius R sweeps R meters past the turn waypoint along the approach axis; "
                    "parallel U-turn tracks spaced closer than 2*R, or non-collinear segments shorter than 2*R "
                    "with a heading change, force wide or ~360-deg loops that can protrude up to 2*R outside the vertices."
                ),
                "geofence_clearance": (
                    f"To keep circular turn arcs inside geofence [{gx_min:g}, {gx_max:g}] x [{gy_min:g}, {gy_max:g}], "
                    f"turn vertices must maintain at least turn radius R clearance from the boundary edges."
                ),
            },
            "bspline": {
                "curve_geometry": (
                    "Clamped cubic B-spline constrained to start/end positions and endpoint tangent headings (heading_deg). "
                    "Long straight segments (> 75m) are subdivided internally; sharp corners without collinear lead-in/lead-out "
                    "waypoints or mismatched endpoint headings can bulge outward."
                ),
            },
        },
        "optical_sensor_physics": {
            "projection": "Nadir-pointing square frustum projected onto terrain elevation z_ground.",
            "swath_width_formula": "W = 2 * max(0, z - z_ground) * tan(radians(fov_degrees) / 2)",
            "footprint_area_formula": "A_sample = W^2 (m^2)",
            "search_coverage_criterion": (
                "Passes iff the union of ground footprints intersected with search_area >= search_area.min_coverage_area. "
                "Select flight altitude z, sensor fov_degrees, and sweep track spacing <= W so parallel swaths overlap cleanly."
            ),
        },
        "clearance_and_energy_criteria": {
            "spatial_clearance": (
                "Every sampled 3D trajectory point must keep Euclidean distance >= buffer_distance from terrain "
                "and every building/NFZ volume."
            ),
            "energy_reserve": (
                "Integrated propulsion + climb power over trajectory duration must leave final_soc >= uav_spec.reserve_ratio."
            ),
        },
        "rules": [
            (
                f"Operational geofence hard limits: X in [{gx_min:g}, {gx_max:g}] m, "
                f"Y in [{gy_min:g}, {gy_max:g}] m, Z in [{geofence.min_altitude:g}, {geofence.max_altitude:g}] m."
            ),
            "All sampled trajectory points must remain clear of all buildings and No-Fly Zones (including NFZ-Alpha [180, 260] x [260, 340], area 6400 m^2) by at least buffer_distance.",
            "If search_area overlaps an NFZ or obstacle, min_coverage_area cannot realistically include unflyable interior area unless side-look/standoff swath covers it.",
            "Supported trajectory_type values are strictly 'bspline' or 'dubins'.",
        ],
    }


def run_passing_scenario(dem, obstacles, geofence, output_dir: str):
    """Executes a valid flight plan verifying spatial clearance, battery life, and optical sensor coverage."""
    print("\n" + "#" * 65)
    print("  RUNNING SCENARIO A: FEASIBLE FLIGHT PATH WITH SENSOR SURVEY (ALL PASS)")
    print("#" * 65)

    waypoints = [
        Waypoint.from_degrees(x=50.0, y=50.0, z=55.0, heading_deg=45.0, velocity=15.0),
        Waypoint.from_degrees(x=100.0, y=180.0, z=60.0, heading_deg=60.0, velocity=16.0),
        Waypoint.from_degrees(x=200.0, y=200.0, z=65.0, heading_deg=15.0, velocity=18.0),
        Waypoint.from_degrees(x=350.0, y=100.0, z=60.0, heading_deg=-30.0, velocity=16.0),
        Waypoint.from_degrees(x=430.0, y=250.0, z=55.0, heading_deg=75.0, velocity=15.0),
        Waypoint.from_degrees(x=380.0, y=420.0, z=50.0, heading_deg=120.0, velocity=14.0),
    ]

    uav = UAVSpecification.from_watt_hours(
        capacity_wh=60.0,
        power_consumption_watts=180.0,
        reserve_ratio=0.20,
        speed_power_coefficient=0.08,
        climb_power_coefficient=5.0,
        name="Surveyor-600"
    )

    sensor = OpticalSensor(fov_degrees=70.0, name="SurveyCam-4K")

    # Search Area: 400m x 400m = 160,000 m^2; requires at least 32,000 m^2 (20%) to pass
    search_area = SearchArea.from_bounds(
        min_x=50.0, min_y=50.0, max_x=450.0, max_y=450.0,
        min_coverage_area=64000.0,
        name="Perimeter Surveillance Area"
    )

    sim = UAVSimulation(
        waypoints=waypoints,
        terrain=dem,
        obstacles=obstacles,
        geofence=geofence,
        uav_spec=uav,
        sensor=sensor,
        search_area=search_area,
        buffer_distance=10.0,
        trajectory_type="bspline"
    )

    report = sim.run()
    print(report.summary())

    chart_file = os.path.join(output_dir, "scenario_a_pass.png")
    sim.visualize(save_path=chart_file, title="Scenario A: Clearance, Energy & Sensor Coverage (PASS)")
    print(f"-> Visualization chart saved to: {chart_file}")

    return report


def run_grid_search_coverage_scenario_fail(dem, obstacles, geofence, output_dir: str):
    """Executes a dedicated grid search mission requiring a minimum coverage area to pass."""
    print("\n" + "#" * 65)
    print("  RUNNING SCENARIO B: SEARCH & RESCUE GRID COVERAGE MISSION (ALL PASS)")
    print("#" * 65)

    # Search Area: 70m x 140m = 9,800 m^2; requires at least 8,330 m^2 (85%) to pass
    search_area = SearchArea.from_bounds(
        min_x=45.0, min_y=260.0, max_x=115.0, max_y=400.0,
        min_coverage_area=9800.0,
        name="Sector Bravo SAR Grid"
    )

    waypoints = [
        Waypoint.from_degrees(x=55.0, y=270.0, z=45.0, heading_deg=90.0, velocity=12.0),
        Waypoint.from_degrees(x=55.0, y=390.0, z=45.0, heading_deg=90.0, velocity=12.0),
        Waypoint.from_degrees(x=80.0, y=390.0, z=45.0, heading_deg=-90.0, velocity=12.0),
        Waypoint.from_degrees(x=80.0, y=270.0, z=45.0, heading_deg=-90.0, velocity=12.0),
        Waypoint.from_degrees(x=105.0, y=270.0, z=45.0, heading_deg=90.0, velocity=12.0),
        Waypoint.from_degrees(x=105.0, y=390.0, z=45.0, heading_deg=90.0, velocity=12.0),
    ]

    uav = UAVSpecification.from_watt_hours(
        capacity_wh=75.0,
        power_consumption_watts=160.0,
        reserve_ratio=0.20,
        name="SearchDrone-SAR"
    )

    sensor = OpticalSensor(fov_degrees=75.0, name="SAR-HighRes-Camera")

    sim = UAVSimulation(
        waypoints=waypoints,
        terrain=dem,
        obstacles=obstacles,
        geofence=geofence,
        uav_spec=uav,
        sensor=sensor,
        search_area=search_area,
        buffer_distance=8.0,
        trajectory_type="bspline",
        trajectory_params={"degree": 2, "constrain_endpoints": False}
    )

    report = sim.run()
    print(report.summary())

    chart_file = os.path.join(output_dir, "scenario_b_grid_coverage_fail.png")
    sim.visualize(save_path=chart_file, title="Scenario B: Search & Rescue Grid Coverage (FAIL)")
    print(f"-> Visualization chart saved to: {chart_file}")

    return report

def run_grid_search_coverage_scenario(dem, obstacles, geofence, output_dir: str):
    """Executes a dedicated grid search mission requiring a minimum coverage area to pass."""
    print("\n" + "#" * 65)
    print("  RUNNING SCENARIO B: SEARCH & RESCUE GRID COVERAGE MISSION (ALL PASS)")
    print("#" * 65)

    # Search Area: 70m x 140m = 9,800 m^2; requires at least 8,330 m^2 (85%) to pass
    search_area = SearchArea.from_bounds(
        min_x=45.0, min_y=260.0, max_x=115.0, max_y=400.0,
        min_coverage_area=8330.0,
        name="Sector Bravo SAR Grid"
    )

    waypoints = [
        Waypoint.from_degrees(x=55.0, y=270.0, z=45.0, heading_deg=90.0, velocity=12.0),
        Waypoint.from_degrees(x=55.0, y=390.0, z=45.0, heading_deg=90.0, velocity=12.0),
        Waypoint.from_degrees(x=80.0, y=390.0, z=45.0, heading_deg=-90.0, velocity=12.0),
        Waypoint.from_degrees(x=80.0, y=270.0, z=45.0, heading_deg=-90.0, velocity=12.0),
        Waypoint.from_degrees(x=105.0, y=270.0, z=45.0, heading_deg=90.0, velocity=12.0),
        Waypoint.from_degrees(x=105.0, y=390.0, z=45.0, heading_deg=90.0, velocity=12.0),
    ]

    uav = UAVSpecification.from_watt_hours(
        capacity_wh=75.0,
        power_consumption_watts=160.0,
        reserve_ratio=0.20,
        name="SearchDrone-SAR"
    )

    sensor = OpticalSensor(fov_degrees=75.0, name="SAR-HighRes-Camera")

    sim = UAVSimulation(
        waypoints=waypoints,
        terrain=dem,
        obstacles=obstacles,
        geofence=geofence,
        uav_spec=uav,
        sensor=sensor,
        search_area=search_area,
        buffer_distance=8.0,
        trajectory_type="bspline",
        trajectory_params={"degree": 2, "constrain_endpoints": False}
    )

    report = sim.run()
    print(report.summary())

    chart_file = os.path.join(output_dir, "scenario_b_grid_coverage.png")
    sim.visualize(save_path=chart_file, title="Scenario B: Search & Rescue Grid Coverage (PASS)")
    print(f"-> Visualization chart saved to: {chart_file}")

    return report


def run_failing_spatial_scenario(dem, obstacles, geofence, output_dir: str):
    """Executes an infeasible flight plan that clips building buffer and breaches NFZ."""
    print("\n" + "#" * 65)
    print("  RUNNING SCENARIO C: SPATIAL CLEARANCE & GEOFENCE BREACH (FAIL)")
    print("#" * 65)

    waypoints = [
        Waypoint.from_degrees(x=50.0, y=50.0, z=40.0, heading_deg=45.0, velocity=15.0),
        Waypoint.from_degrees(x=150.0, y=150.0, z=42.0, heading_deg=45.0, velocity=15.0),
        Waypoint.from_degrees(x=220.0, y=300.0, z=50.0, heading_deg=60.0, velocity=16.0),
        Waypoint.from_degrees(x=320.0, y=420.0, z=115.0, heading_deg=45.0, velocity=15.0),
    ]

    uav = UAVSpecification.from_watt_hours(capacity_wh=60.0, power_consumption_watts=180.0, reserve_ratio=0.20)

    sim = UAVSimulation(
        waypoints=waypoints,
        terrain=dem,
        obstacles=obstacles,
        geofence=geofence,
        uav_spec=uav,
        buffer_distance=10.0,
        trajectory_type="bspline"
    )

    report = sim.run()
    print(report.summary())

    chart_file = os.path.join(output_dir, "scenario_c_fail.png")
    sim.visualize(save_path=chart_file, title="Scenario C: Clearance & Geofence Breaches (FAIL)")
    print(f"-> Visualization chart saved to: {chart_file}")

    return report


def run_energy_depleted_scenario(dem, obstacles, geofence, output_dir: str):
    """Executes a spatially clear trajectory but with insufficient battery capacity."""
    print("\n" + "#" * 65)
    print("  RUNNING SCENARIO D: INSUFFICIENT BATTERY / ENERGY EXHAUSTION (FAIL)")
    print("#" * 65)

    waypoints = [
        Waypoint.from_degrees(x=50.0, y=50.0, z=55.0, heading_deg=45.0, velocity=15.0),
        Waypoint.from_degrees(x=100.0, y=180.0, z=60.0, heading_deg=60.0, velocity=16.0),
        Waypoint.from_degrees(x=200.0, y=200.0, z=65.0, heading_deg=15.0, velocity=18.0),
        Waypoint.from_degrees(x=350.0, y=100.0, z=60.0, heading_deg=-30.0, velocity=16.0),
        Waypoint.from_degrees(x=430.0, y=250.0, z=55.0, heading_deg=75.0, velocity=15.0),
        Waypoint.from_degrees(x=380.0, y=420.0, z=50.0, heading_deg=120.0, velocity=14.0),
    ]

    undersized_uav = UAVSpecification.from_watt_hours(
        capacity_wh=1.2,
        power_consumption_watts=190.0,
        reserve_ratio=0.20,
        name="MicroDrone-Compact"
    )

    sim = UAVSimulation(
        waypoints=waypoints,
        terrain=dem,
        obstacles=obstacles,
        geofence=geofence,
        uav_spec=undersized_uav,
        buffer_distance=10.0,
        trajectory_type="bspline"
    )

    report = sim.run()
    print(report.summary())

    chart_file = os.path.join(output_dir, "scenario_d_energy_fail.png")
    sim.visualize(save_path=chart_file, title="Scenario D: Battery Depletion Mid-Flight (FAIL)")
    print(f"-> Visualization chart saved to: {chart_file}")

    return report


def main():
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print("  UAV 3D TRAJECTORY CLEARANCE, ENERGY & SENSOR SIMULATION")
    print("=" * 65)

    dem, obstacles, geofence = create_sample_environment()

    report = run_passing_scenario(dem, obstacles, geofence, output_dir)
    run_grid_search_coverage_scenario(dem, obstacles, geofence, output_dir)
    run_grid_search_coverage_scenario_fail(dem, obstacles, geofence, output_dir)
    run_failing_spatial_scenario(dem, obstacles, geofence, output_dir)
    run_energy_depleted_scenario(dem, obstacles, geofence, output_dir)

    print("\n" + "=" * 65)
    print("  All simulation scenarios completed successfully!")
    print(f"  Artifacts and plots generated in: {output_dir}")
    print("=" * 65)


if __name__ == "__main__":
    main()
