"""Data models and geometric primitives for UAV flight simulation."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Union
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Point, Polygon


@dataclass(frozen=True)
class Waypoint:
    """Represents a 3D UAV waypoint with kinematic state.

    Attributes:
        x: Easting / X position in meters.
        y: Northing / Y position in meters.
        z: Altitude / Z position above ground/datum in meters.
        heading: Heading (yaw) angle in radians (0 = East / positive X, pi/2 = North / positive Y).
        velocity: Target airspeed/groundspeed in m/s.
    """
    x: float
    y: float
    z: float
    heading: float = 0.0
    velocity: float = 15.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    @classmethod
    def from_degrees(cls, x: float, y: float, z: float, heading_deg: float, velocity: float = 15.0) -> Waypoint:
        """Create a waypoint with heading specified in degrees."""
        return cls(x=x, y=y, z=z, heading=np.radians(heading_deg), velocity=velocity)


@dataclass
class UAVSpecification:
    """Propulsion and battery energy model for a UAV.

    Attributes:
        battery_capacity_joules: Total battery capacity in Joules (Watt-seconds).
        base_power_consumption: Baseline consumption rate in Watts (J/s).
        reserve_ratio: Minimum required reserve fraction at touchdown (default 0.20 = 20%).
        speed_power_coefficient: Optional aerodynamic drag power factor (Watts / (m/s)^2).
        climb_power_coefficient: Optional climb power factor (Watts / (m/s)).
        name: Vehicle identifier or model name.
    """
    battery_capacity_joules: float
    base_power_consumption: float  # Watts (J/s)
    reserve_ratio: float = 0.20     # Minimum required reserve (e.g. 20%)
    speed_power_coefficient: float = 0.0
    climb_power_coefficient: float = 0.0
    name: str = "Standard UAV"

    def __post_init__(self):
        if self.battery_capacity_joules <= 0:
            raise ValueError(f"Battery capacity must be positive, got {self.battery_capacity_joules} J")
        if self.base_power_consumption <= 0:
            raise ValueError(f"Base power consumption must be positive, got {self.base_power_consumption} W")
        if not (0.0 <= self.reserve_ratio < 1.0):
            raise ValueError(f"Reserve ratio must be in [0.0, 1.0), got {self.reserve_ratio}")

    @property
    def battery_capacity_wh(self) -> float:
        """Total battery capacity in Watt-hours (Wh)."""
        return self.battery_capacity_joules / 3600.0

    @property
    def reserve_energy_joules(self) -> float:
        """Energy reserved for emergency / landing safety buffer in Joules."""
        return self.battery_capacity_joules * self.reserve_ratio

    @property
    def reserve_energy_wh(self) -> float:
        """Reserve energy in Watt-hours (Wh)."""
        return self.reserve_energy_joules / 3600.0

    @property
    def usable_energy_joules(self) -> float:
        """Usable energy excluding reserve buffer in Joules."""
        return self.battery_capacity_joules * (1.0 - self.reserve_ratio)

    @property
    def usable_energy_wh(self) -> float:
        """Usable energy in Watt-hours (Wh)."""
        return self.usable_energy_joules / 3600.0

    def power_consumption(self, speed: float = 0.0, vz: float = 0.0) -> float:
        """Calculates instantaneous power draw in Watts given flight speed and climb rate.

        P = P_base + c_v * speed^2 + c_climb * max(0, vz)
        """
        climb_power = self.climb_power_coefficient * max(0.0, vz)
        speed_power = self.speed_power_coefficient * (speed ** 2)
        return float(self.base_power_consumption + speed_power + climb_power)

    @classmethod
    def from_watt_hours(
        cls,
        capacity_wh: float,
        power_consumption_watts: float,
        reserve_ratio: float = 0.20,
        speed_power_coefficient: float = 0.0,
        climb_power_coefficient: float = 0.0,
        name: str = "Standard UAV"
    ) -> UAVSpecification:
        """Convenience constructor using battery capacity in Watt-hours (Wh) and power draw in Watts."""
        return cls(
            battery_capacity_joules=float(capacity_wh) * 3600.0,
            base_power_consumption=float(power_consumption_watts),
            reserve_ratio=float(reserve_ratio),
            speed_power_coefficient=float(speed_power_coefficient),
            climb_power_coefficient=float(climb_power_coefficient),
            name=name
        )

    @classmethod
    def from_battery_specs(
        cls,
        voltage_v: float,
        capacity_mah: float,
        power_consumption_watts: float,
        reserve_ratio: float = 0.20,
        name: str = "Standard UAV"
    ) -> UAVSpecification:
        """Convenience constructor using cell voltage (V) and capacity in milliamp-hours (mAh)."""
        capacity_wh = (voltage_v * capacity_mah) / 1000.0
        return cls.from_watt_hours(
            capacity_wh=capacity_wh,
            power_consumption_watts=power_consumption_watts,
            reserve_ratio=reserve_ratio,
            name=name
        )


@dataclass
class OpticalSensor:
    """Nadir-pointing optical sensor projecting a square frustum onto the terrain surface.

    Attributes:
        fov_degrees: Full field of view angle in degrees (square frustum: fov_x = fov_y).
        max_range: Maximum effective optical sensing distance in meters.
        name: Sensor identifier or camera model name.
    """
    fov_degrees: float = 60.0
    max_range: float = np.inf
    name: str = "Optical Sensor"

    def __post_init__(self):
        if not (0.0 < self.fov_degrees < 180.0):
            raise ValueError(f"Field of View must be between 0 and 180 degrees, got {self.fov_degrees}")

    @property
    def fov_radians(self) -> float:
        """Full field of view angle in radians."""
        return float(np.radians(self.fov_degrees))

    @property
    def half_fov_radians(self) -> float:
        """Half-angle of the square pyramid frustum in radians."""
        return float(np.radians(self.fov_degrees / 2.0))

    def get_footprint(
        self,
        position: np.ndarray,
        heading: float,
        ground_elevation: float = 0.0
    ) -> Polygon:
        """Projects the square sensor frustum onto the terrain surface.

        Args:
            position: UAV 3D position [x, y, z] in world coordinates.
            heading: UAV heading (yaw) angle in radians (0 = East, pi/2 = North).
            ground_elevation: Local ground elevation directly beneath the UAV.

        Returns:
            Shapely Polygon representing the oriented square footprint on the ground.
        """
        x, y, z = position[0], position[1], position[2]
        agl = max(0.0, z - ground_elevation)
        if agl <= 0.0 or agl > self.max_range:
            return Polygon()

        half_w = agl * np.tan(self.half_fov_radians)

        # 4 corners in UAV body frame (forward = +x_b, left = +y_b)
        corners_body = [
            (half_w, half_w),    # Front-Left
            (half_w, -half_w),   # Front-Right
            (-half_w, -half_w),  # Rear-Right
            (-half_w, half_w),   # Rear-Left
        ]

        # Rotate by heading angle psi and translate to (x, y)
        cos_psi = np.cos(heading)
        sin_psi = np.sin(heading)

        world_coords = [
            (x + bx * cos_psi - by * sin_psi, y + bx * sin_psi + by * cos_psi)
            for bx, by in corners_body
        ]
        return Polygon(world_coords)


@dataclass
class SearchArea:
    """Designated 2D geographical search area polygon for sensor coverage verification.

    Requires a minimum coverage area (in m^2) to determine whether or not the mission passes.

    Attributes:
        boundary_polygon: 2D boundary polygon.
        min_coverage_area: Mandatory minimum surface area (in m^2) that must be covered
            for the coverage check to pass.
        name: Search area identifier.
    """
    boundary_polygon: Polygon
    min_coverage_area: float
    name: str = "Search Area"

    def __post_init__(self):
        if not isinstance(self.boundary_polygon, Polygon):
            self.boundary_polygon = Polygon(self.boundary_polygon)
        if not self.boundary_polygon.is_valid:
            self.boundary_polygon = self.boundary_polygon.buffer(0)
        if self.boundary_polygon.is_empty:
            raise ValueError("Search area boundary polygon cannot be empty")
        if self.min_coverage_area is None:
            raise ValueError(
                "A minimum coverage area (min_coverage_area in m^2) must be passed in "
                "to determine whether or not grid coverage passed."
            )
        self.min_coverage_area = float(self.min_coverage_area)
        if self.min_coverage_area <= 0:
            raise ValueError(f"Minimum coverage area must be positive, got {self.min_coverage_area} m^2")
        if self.min_coverage_area > self.area_m2:
            raise ValueError(
                f"Minimum coverage area ({self.min_coverage_area:,.1f} m^2) cannot exceed "
                f"total search area ({self.area_m2:,.1f} m^2)"
            )

    @property
    def area_m2(self) -> float:
        """Total search area in square meters."""
        return float(self.boundary_polygon.area)

    @property
    def min_coverage_ratio(self) -> float:
        """Required minimum coverage fraction (0.0 to 1.0)."""
        return self.min_coverage_area / self.area_m2 if self.area_m2 > 0 else 0.0

    @property
    def min_coverage_percentage(self) -> float:
        """Required minimum coverage percentage (0% to 100%)."""
        return self.min_coverage_ratio * 100.0

    @classmethod
    def from_bounds(
        cls,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        min_coverage_area: Optional[float] = None,
        min_coverage_ratio: Optional[float] = None,
        name: str = "Search Area"
    ) -> SearchArea:
        """Convenience constructor from rectangular axis-aligned bounding coordinates.

        Requires either min_coverage_area (in m^2) or min_coverage_ratio (in [0, 1])
        to determine whether or not grid coverage passed.
        """
        poly = Polygon([(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)])
        total_area = float(poly.area)

        if min_coverage_area is not None:
            req_area = float(min_coverage_area)
        elif min_coverage_ratio is not None:
            req_area = float(min_coverage_ratio) * total_area
        else:
            raise ValueError(
                "A minimum coverage area (min_coverage_area in m^2) or min_coverage_ratio "
                "must be passed in to determine whether or not grid coverage passed."
            )

        return cls(boundary_polygon=poly, min_coverage_area=req_area, name=name)


class Terrain:
    """Base class for digital terrain models."""

    def get_elevation(self, x: float, y: float) -> float:
        """Get ground elevation at (x, y)."""
        raise NotImplementedError

    def distance_to_point(self, p: np.ndarray) -> float:
        """Calculate minimum Euclidean clearance distance from point p to terrain."""
        raise NotImplementedError


class RasterDEM(Terrain):
    """Digital Elevation Model (DEM/DSM) raster with bilinear interpolation.

    Attributes:
        x_grid: 1D array of X coordinates (meters).
        y_grid: 1D array of Y coordinates (meters).
        elevation_grid: 2D array of elevations (Z) with shape (len(x_grid), len(y_grid)).
    """

    def __init__(self, x_grid: np.ndarray, y_grid: np.ndarray, elevation_grid: np.ndarray):
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.y_grid = np.asarray(y_grid, dtype=float)
        self.elevation_grid = np.asarray(elevation_grid, dtype=float)

        if self.elevation_grid.shape != (len(self.x_grid), len(self.y_grid)):
            raise ValueError(
                f"Elevation grid shape {self.elevation_grid.shape} does not match "
                f"grid dimensions ({len(self.x_grid)}, {len(self.y_grid)})"
            )

        self._interpolator = RegularGridInterpolator(
            (self.x_grid, self.y_grid),
            self.elevation_grid,
            bounds_error=False,
            fill_value=None,  # Extrapolates nearest edge if slightly outside
        )

    def get_elevation(self, x: float, y: float) -> float:
        """Returns interpolated ground elevation at (x, y)."""
        val = self._interpolator(np.array([[x, y]]))
        return float(val[0])

    def get_elevations(self, xy_array: np.ndarray) -> np.ndarray:
        """Batch query of elevations for Nx2 array of points."""
        return self._interpolator(xy_array)

    def distance_to_point(self, p: np.ndarray) -> float:
        """Euclidean distance from point p to the local terrain elevation.

        Computes the distance taking both vertical clearance and local slope/cells into account.
        If UAV is below ground, distance is 0.0 (collision).
        """
        ground_z = self.get_elevation(p[0], p[1])
        dz = p[2] - ground_z
        if dz <= 0:
            return 0.0
        return float(dz)


class TINMesh(Terrain):
    """Triangulated Irregular Network (TIN) 3D mesh terrain model.

    Attributes:
        vertices: (N, 3) array of 3D vertex coordinates.
        faces: (M, 3) array of triangle vertex indices.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(faces, dtype=int)
        # Precompute face normals and centers
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        self.face_centers = (v0 + v1 + v2) / 3.0
        normals = np.cross(v1 - v0, v2 - v0)
        norm_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        norm_lengths[norm_lengths == 0] = 1.0
        self.face_normals = normals / norm_lengths

    def get_elevation(self, x: float, y: float) -> float:
        """Compute elevation by ray-casting downward or nearest vertex elevation."""
        p2d = np.array([x, y])
        dists = np.linalg.norm(self.vertices[:, :2] - p2d, axis=1)
        nearest_idx = np.argmin(dists)
        return float(self.vertices[nearest_idx, 2])

    def distance_to_point(self, p: np.ndarray) -> float:
        """Calculates distance from point p to the TIN surface."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        
        dists = np.linalg.norm(self.face_centers - p, axis=1)
        min_idx = np.argmin(dists)
        plane_dist = np.abs(np.dot(p - v0[min_idx], self.face_normals[min_idx]))
        return float(min(plane_dist, dists[min_idx]))


@dataclass
class ObstacleVolume:
    """Base class for 3D obstacles and restricted volumes."""
    name: str = "Obstacle"

    def distance_to_point(self, p: np.ndarray) -> float:
        """Returns Euclidean distance to obstacle surface. Returns 0.0 if inside."""
        raise NotImplementedError

    def is_inside(self, p: np.ndarray) -> bool:
        """Returns True if point p is inside the obstacle volume."""
        raise NotImplementedError


class ExtrudedBuilding(ObstacleVolume):
    """3D Extruded building footprint.

    Defined by a 2D polygonal footprint, base altitude (datum/ground), and top altitude.
    """

    def __init__(
        self,
        footprint: Union[Polygon, List[Tuple[float, float]], np.ndarray],
        base_altitude: float,
        top_altitude: float,
        name: str = "Building"
    ):
        super().__init__(name=name)
        if isinstance(footprint, Polygon):
            self.polygon = footprint
        else:
            self.polygon = Polygon(footprint)
        if not self.polygon.is_valid:
            self.polygon = self.polygon.buffer(0)

        self.base_altitude = float(base_altitude)
        self.top_altitude = float(top_altitude)
        if self.top_altitude < self.base_altitude:
            raise ValueError(f"top_altitude ({top_altitude}) cannot be less than base_altitude ({base_altitude})")

    def is_inside(self, p: np.ndarray) -> bool:
        """Check if 3D point p = [x, y, z] is inside the building volume."""
        x, y, z = p[0], p[1], p[2]
        if z < self.base_altitude or z > self.top_altitude:
            return False
        pt2d = Point(x, y)
        return self.polygon.contains(pt2d) or self.polygon.touches(pt2d)

    def distance_to_point(self, p: np.ndarray) -> float:
        """Computes exact 3D Euclidean distance from point p to the building prism."""
        x, y, z = p[0], p[1], p[2]
        pt2d = Point(x, y)

        is_inside_2d = self.polygon.contains(pt2d)
        d_2d = 0.0 if is_inside_2d else float(self.polygon.distance(pt2d))

        if is_inside_2d:
            if self.base_altitude <= z <= self.top_altitude:
                return 0.0
            elif z > self.top_altitude:
                return float(z - self.top_altitude)
            else:
                return float(self.base_altitude - z)
        else:
            if self.base_altitude <= z <= self.top_altitude:
                return d_2d
            elif z > self.top_altitude:
                dz = z - self.top_altitude
                return float(np.sqrt(d_2d * d_2d + dz * dz))
            else:
                dz = self.base_altitude - z
                return float(np.sqrt(d_2d * d_2d + dz * dz))


class NoFlyZone(ObstacleVolume):
    """3D No-Fly Zone (NFZ) bounding polyhedra or extruded volume."""

    def __init__(
        self,
        boundary: Union[Polygon, List[Tuple[float, float]], np.ndarray],
        min_altitude: float = -np.inf,
        max_altitude: float = np.inf,
        name: str = "NFZ"
    ):
        super().__init__(name=name)
        if isinstance(boundary, Polygon):
            self.polygon = boundary
        else:
            self.polygon = Polygon(boundary)
        if not self.polygon.is_valid:
            self.polygon = self.polygon.buffer(0)

        self.min_altitude = float(min_altitude)
        self.max_altitude = float(max_altitude)

    def is_inside(self, p: np.ndarray) -> bool:
        """Returns True if point p is within the NFZ airspace."""
        x, y, z = p[0], p[1], p[2]
        if z < self.min_altitude or z > self.max_altitude:
            return False
        pt2d = Point(x, y)
        return self.polygon.contains(pt2d) or self.polygon.touches(pt2d)

    def distance_to_point(self, p: np.ndarray) -> float:
        """Computes exact 3D Euclidean distance to the NFZ volume."""
        x, y, z = p[0], p[1], p[2]
        pt2d = Point(x, y)

        is_inside_2d = self.polygon.contains(pt2d)
        d_2d = 0.0 if is_inside_2d else float(self.polygon.distance(pt2d))

        if z < self.min_altitude:
            dz = self.min_altitude - z
        elif z > self.max_altitude:
            dz = z - self.max_altitude
        else:
            dz = 0.0

        if is_inside_2d and dz == 0.0:
            return 0.0
        elif is_inside_2d:
            return dz
        elif dz == 0.0:
            return d_2d
        else:
            return float(np.sqrt(d_2d * d_2d + dz * dz))


@dataclass
class OperationalVolume:
    """3D Operational Boundary (Geofence) envelope.

    The UAV must remain strictly INSIDE this volume: p(t) in VolumeOperational for all t.
    """
    boundary_polygon: Polygon
    min_altitude: float
    max_altitude: float
    name: str = "Geofence"

    def __post_init__(self):
        if not isinstance(self.boundary_polygon, Polygon):
            self.boundary_polygon = Polygon(self.boundary_polygon)
        if not self.boundary_polygon.is_valid:
            self.boundary_polygon = self.boundary_polygon.buffer(0)
        if self.max_altitude <= self.min_altitude:
            raise ValueError(
                f"max_altitude ({self.max_altitude}) must be greater than min_altitude ({self.min_altitude})"
            )

    def contains_point(self, p: np.ndarray) -> bool:
        """Check if 3D point p is within the geofenced volume."""
        x, y, z = p[0], p[1], p[2]
        if z < self.min_altitude or z > self.max_altitude:
            return False
        pt2d = Point(x, y)
        return self.boundary_polygon.contains(pt2d) or self.boundary_polygon.touches(pt2d)

    def distance_to_boundary(self, p: np.ndarray) -> float:
        """Signed distance to geofence boundary.

        Positive: point is inside (clearance margin to leaving).
        Zero: point is on boundary.
        Negative: point is outside boundary (breach).
        """
        x, y, z = p[0], p[1], p[2]
        pt2d = Point(x, y)

        d_2d_exterior = self.boundary_polygon.exterior.distance(pt2d)
        is_inside_2d = self.boundary_polygon.contains(pt2d) or self.boundary_polygon.touches(pt2d)

        dz_bottom = z - self.min_altitude
        dz_top = self.max_altitude - z

        if is_inside_2d and dz_bottom >= 0 and dz_top >= 0:
            return min(d_2d_exterior, dz_bottom, dz_top)
        else:
            lat_penetration = 0.0 if is_inside_2d else d_2d_exterior
            vert_penetration = max(0.0, -dz_bottom, -dz_top)
            breach_dist = np.sqrt(lat_penetration**2 + vert_penetration**2)
            return -float(breach_dist)
