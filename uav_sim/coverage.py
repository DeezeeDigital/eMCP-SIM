"""Optical sensor square frustum projection and search area coverage simulation."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Union, Dict, Any
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

from uav_sim.models import OpticalSensor, SearchArea, Terrain
from uav_sim.trajectory import Trajectory


@dataclass
class CoverageResult:
    """Quantitative outcome of optical sensor surface coverage simulation."""
    passed: bool
    total_terrain_covered_m2: float
    search_area_m2: float
    search_area_covered_m2: float
    coverage_percentage: float
    min_coverage_area_required_m2: float
    min_coverage_percentage_required: float
    covered_polygon: Union[Polygon, MultiPolygon]
    search_area_covered_polygon: Optional[Union[Polygon, MultiPolygon]] = None
    uncovered_polygon: Optional[Union[Polygon, MultiPolygon]] = None
    num_footprints: int = 0

    @property
    def min_passing_percentage(self) -> float:
        """Minimum coverage percentage required to pass."""
        return self.min_coverage_percentage_required

    def to_dict(self) -> Dict[str, Any]:
        """Returns structured dictionary of coverage results."""
        return {
            "passed": self.passed,
            "total_terrain_covered_m2": round(self.total_terrain_covered_m2, 2),
            "search_area_m2": round(self.search_area_m2, 2),
            "search_area_covered_m2": round(self.search_area_covered_m2, 2),
            "coverage_percentage": round(self.coverage_percentage, 2),
            "min_passing_percentage": round(self.min_passing_percentage, 2),
            "min_coverage_area_required_m2": round(self.min_coverage_area_required_m2, 2),
            "num_footprints": self.num_footprints,
        }


class SensorCoverageSimulator:
    """Simulates dynamic optical sensor square frustum coverage over terrain and search zones."""

    def __init__(
        self,
        sensor: OpticalSensor,
        search_area: Optional[SearchArea] = None,
        terrain: Optional[Terrain] = None,
        dt_sample: float = 0.25,
    ):
        """
        Args:
            sensor: OpticalSensor definition with square FOV.
            search_area: Designated 2D geographical search area polygon with required min_coverage_area.
            terrain: Digital elevation model (or ground elevation provider).
            dt_sample: Temporal sampling interval for projecting frustum footprints.
        """
        self.sensor = sensor
        self.search_area = search_area
        self.terrain = terrain
        self.dt_sample = float(dt_sample)

    def simulate_coverage(self, trajectory: Trajectory) -> CoverageResult:
        """Projects sensor frustum along the flight path and evaluates minimum coverage area pass criteria."""
        samples = trajectory.sample_temporal(dt=self.dt_sample)

        footprints: List[Polygon] = []
        for s in samples:
            ground_z = 0.0
            if self.terrain is not None:
                ground_z = self.terrain.get_elevation(s.position[0], s.position[1])

            fp = self.sensor.get_footprint(
                position=s.position,
                heading=s.heading,
                ground_elevation=ground_z
            )
            if not fp.is_empty and fp.is_valid:
                footprints.append(fp)

        # Merge individual footprints into continuous covered swath
        if len(footprints) > 0:
            covered_swath = unary_union(footprints)
            if not covered_swath.is_valid:
                covered_swath = covered_swath.buffer(0)
        else:
            covered_swath = Polygon()

        total_terrain_covered = float(covered_swath.area)

        # Intersect with Search Area if specified
        if self.search_area is not None:
            s_poly = self.search_area.boundary_polygon
            search_covered = covered_swath.intersection(s_poly)
            uncovered = s_poly.difference(covered_swath)

            search_area_m2 = self.search_area.area_m2
            search_covered_m2 = float(search_covered.area)
            coverage_pct = (search_covered_m2 / search_area_m2) * 100.0 if search_area_m2 > 0 else 0.0

            min_req_area_m2 = self.search_area.min_coverage_area
            min_req_pct = self.search_area.min_coverage_percentage

            # Pass criterion: Covered area must be >= required minimum coverage area
            passed = search_covered_m2 >= min_req_area_m2

            return CoverageResult(
                passed=passed,
                total_terrain_covered_m2=total_terrain_covered,
                search_area_m2=search_area_m2,
                search_area_covered_m2=search_covered_m2,
                coverage_percentage=float(coverage_pct),
                min_coverage_area_required_m2=float(min_req_area_m2),
                min_coverage_percentage_required=float(min_req_pct),
                covered_polygon=covered_swath,
                search_area_covered_polygon=search_covered,
                uncovered_polygon=uncovered,
                num_footprints=len(footprints)
            )
        else:
            return CoverageResult(
                passed=True,
                total_terrain_covered_m2=total_terrain_covered,
                search_area_m2=0.0,
                search_area_covered_m2=0.0,
                coverage_percentage=100.0,
                min_coverage_area_required_m2=0.0,
                min_coverage_percentage_required=0.0,
                covered_polygon=covered_swath,
                search_area_covered_polygon=None,
                uncovered_polygon=None,
                num_footprints=len(footprints)
            )
