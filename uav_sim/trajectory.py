"""Continuous 3D trajectory generation using kinematic primitives (B-spline & Dubins Airplane)."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union
import numpy as np
from scipy.interpolate import make_interp_spline

from uav_sim.models import Waypoint


@dataclass
class TrajectorySample:
    """A sampled state along the trajectory at time t."""
    t: float
    position: np.ndarray    # [x, y, z]
    velocity: np.ndarray    # [vx, vy, vz]
    speed: float            # ||v||
    heading: float          # yaw angle psi in radians
    pitch: float            # flight path angle gamma in radians


class Trajectory(ABC):
    """Abstract base class for continuous 3D UAV trajectories."""

    @property
    @abstractmethod
    def duration(self) -> float:
        """Total trajectory duration T in seconds."""
        pass

    @abstractmethod
    def position(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """Returns 3D position p(t) = [x(t), y(t), z(t)]."""
        pass

    @abstractmethod
    def velocity(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """Returns 3D velocity vector v(t) = [vx(t), vy(t), vz(t)]."""
        pass

    def speed(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Returns scalar speed ||v(t)|| in m/s."""
        v = self.velocity(t)
        if isinstance(t, (int, float)) or (isinstance(t, np.ndarray) and t.ndim == 0):
            return float(np.linalg.norm(v))
        return np.linalg.norm(v, axis=1)

    def heading(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Returns heading angle psi(t) in radians."""
        v = self.velocity(t)
        if isinstance(t, (int, float)) or (isinstance(t, np.ndarray) and t.ndim == 0):
            return float(np.arctan2(v[1], v[0]))
        return np.arctan2(v[:, 1], v[:, 0])

    def pitch(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Returns flight path angle gamma(t) in radians."""
        v = self.velocity(t)
        if isinstance(t, (int, float)) or (isinstance(t, np.ndarray) and t.ndim == 0):
            v_horiz = np.hypot(v[0], v[1])
            return float(np.arctan2(v[2], v_horiz))
        v_horiz = np.hypot(v[:, 0], v[:, 1])
        return np.arctan2(v[:, 2], v_horiz)

    def sample_temporal(self, dt: float = 0.1) -> List[TrajectorySample]:
        """Sample trajectory at uniform time intervals dt."""
        t_arr = np.arange(0.0, self.duration, dt)
        if len(t_arr) == 0 or t_arr[-1] < self.duration:
            t_arr = np.append(t_arr, self.duration)
        return self._evaluate_samples(t_arr)

    def sample_spatial(self, max_step: float = 1.0) -> List[TrajectorySample]:
        """Sample trajectory with maximum spatial step between adjacent points."""
        v_est = 15.0
        dt_est = max_step / max(v_est, 1.0)
        t_arr = np.arange(0.0, self.duration, dt_est)
        if len(t_arr) == 0 or t_arr[-1] < self.duration:
            t_arr = np.append(t_arr, self.duration)

        samples = self._evaluate_samples(t_arr)
        refined_times = [0.0]
        for i in range(len(samples) - 1):
            p1 = samples[i].position
            p2 = samples[i+1].position
            dist = np.linalg.norm(p2 - p1)
            if dist > max_step:
                sub_count = int(np.ceil(dist / max_step))
                sub_t = np.linspace(samples[i].t, samples[i+1].t, sub_count + 1)[1:]
                refined_times.extend(sub_t)
            else:
                refined_times.append(samples[i+1].t)
        return self._evaluate_samples(np.array(refined_times))

    def _evaluate_samples(self, t_arr: np.ndarray) -> List[TrajectorySample]:
        """Evaluate dense samples from array of time points."""
        positions = self.position(t_arr)
        velocities = self.velocity(t_arr)
        speeds = np.linalg.norm(velocities, axis=1)
        headings = np.arctan2(velocities[:, 1], velocities[:, 0])
        v_horiz = np.hypot(velocities[:, 0], velocities[:, 1])
        pitches = np.arctan2(velocities[:, 2], np.maximum(v_horiz, 1e-6))

        samples = []
        for i, t in enumerate(t_arr):
            samples.append(
                TrajectorySample(
                    t=float(t),
                    position=positions[i],
                    velocity=velocities[i],
                    speed=float(speeds[i]),
                    heading=float(headings[i]),
                    pitch=float(pitches[i])
                )
            )
        return samples


class BSplineTrajectory(Trajectory):
    """3D continuous B-spline trajectory generator interpolating waypoints.

    Provides smooth C2 curvature continuity with analytical velocity and heading.
    """

    def __init__(
        self,
        waypoints: List[Waypoint],
        degree: int = 3,
        constrain_endpoints: bool = True,
        max_segment_length: Optional[float] = 75.0,
    ):
        if len(waypoints) < 2:
            raise ValueError("At least 2 waypoints are required to construct a trajectory.")
        self.waypoints = waypoints

        # Filter near-duplicate consecutive waypoints and subdivide long segments for cubic+
        # splines to prevent interpolation overshoot ("Runge bulging") on sparse legs.
        eval_waypoints: List[Waypoint] = [waypoints[0]]
        for wp in waypoints[1:]:
            prev = eval_waypoints[-1]
            dist = float(np.linalg.norm(wp.position - prev.position))
            if dist < 1e-6:
                continue
            if (
                degree >= 3
                and max_segment_length is not None
                and max_segment_length > 0.0
                and dist > max_segment_length
            ):
                num_sub = int(np.ceil(dist / max_segment_length))
                for k in range(1, num_sub):
                    frac = k / num_sub
                    pos = prev.position + frac * (wp.position - prev.position)
                    vel = prev.velocity + frac * (wp.velocity - prev.velocity)
                    seg_heading = float(np.arctan2(wp.y - prev.y, wp.x - prev.x))
                    eval_waypoints.append(
                        Waypoint(
                            x=float(pos[0]),
                            y=float(pos[1]),
                            z=float(pos[2]),
                            heading=seg_heading,
                            velocity=float(vel),
                        )
                    )
            eval_waypoints.append(wp)

        if len(eval_waypoints) < 2:
            raise ValueError("At least 2 distinct waypoints are required to construct a trajectory.")

        self.degree = min(degree, len(eval_waypoints) - 1)

        # 1. Parameterize waypoints by estimated travel time based on distance & velocity
        pts = np.array([w.position for w in eval_waypoints])
        diffs = np.diff(pts, axis=0)
        dists = np.linalg.norm(diffs, axis=1)

        seg_times = []
        for i in range(len(dists)):
            v_avg = 0.5 * (eval_waypoints[i].velocity + eval_waypoints[i+1].velocity)
            v_avg = max(v_avg, 1.0)
            seg_times.append(dists[i] / v_avg)

        t_nodes = np.zeros(len(eval_waypoints))
        t_nodes[1:] = np.cumsum(seg_times)
        self._t_nodes = t_nodes
        self._total_duration = float(t_nodes[-1])

        # 2. Boundary conditions: make_interp_spline expects (left_bc, right_bc)
        bc_type = None
        if constrain_endpoints and self.degree >= 3:
            w0 = eval_waypoints[0]
            v0 = w0.velocity
            v0_vec = np.array([v0 * np.cos(w0.heading), v0 * np.sin(w0.heading), 0.0])

            w_end = eval_waypoints[-1]
            v_end = w_end.velocity
            vend_vec = np.array([v_end * np.cos(w_end.heading), v_end * np.sin(w_end.heading), 0.0])

            bc_type = (([(1, v0_vec[0])], [(1, vend_vec[0])]),
                       ([(1, v0_vec[1])], [(1, vend_vec[1])]),
                       ([(1, v0_vec[2])], [(1, vend_vec[2])]))

        # 3. Fit spline components for x, y, z
        try:
            if bc_type is not None:
                spl_x = make_interp_spline(t_nodes, pts[:, 0], k=self.degree, bc_type=bc_type[0])
                spl_y = make_interp_spline(t_nodes, pts[:, 1], k=self.degree, bc_type=bc_type[1])
                spl_z = make_interp_spline(t_nodes, pts[:, 2], k=self.degree, bc_type=bc_type[2])
            else:
                spl_x = make_interp_spline(t_nodes, pts[:, 0], k=self.degree)
                spl_y = make_interp_spline(t_nodes, pts[:, 1], k=self.degree)
                spl_z = make_interp_spline(t_nodes, pts[:, 2], k=self.degree)
        except Exception:
            spl_x = make_interp_spline(t_nodes, pts[:, 0], k=self.degree)
            spl_y = make_interp_spline(t_nodes, pts[:, 1], k=self.degree)
            spl_z = make_interp_spline(t_nodes, pts[:, 2], k=self.degree)

        self._spl_x = spl_x
        self._spl_y = spl_y
        self._spl_z = spl_z

        self._dspl_x = spl_x.derivative()
        self._dspl_y = spl_y.derivative()
        self._dspl_z = spl_z.derivative()

    @property
    def duration(self) -> float:
        return self._total_duration

    def position(self, t: Union[float, np.ndarray]) -> np.ndarray:
        t_clamped = np.clip(np.asarray(t), 0.0, self.duration)
        is_scalar = (t_clamped.ndim == 0)
        x = self._spl_x(t_clamped)
        y = self._spl_y(t_clamped)
        z = self._spl_z(t_clamped)
        if is_scalar:
            return np.array([float(x), float(y), float(z)])
        return np.column_stack([x, y, z])

    def velocity(self, t: Union[float, np.ndarray]) -> np.ndarray:
        t_clamped = np.clip(np.asarray(t), 0.0, self.duration)
        is_scalar = (t_clamped.ndim == 0)
        vx = self._dspl_x(t_clamped)
        vy = self._dspl_y(t_clamped)
        vz = self._dspl_z(t_clamped)
        if is_scalar:
            return np.array([float(vx), float(vy), float(vz)])
        return np.column_stack([vx, vy, vz])


class DubinsSegment:
    """A single 2D Dubins segment (L/R arc or Straight line)."""
    def __init__(self, mode: str, length: float, start_state: np.ndarray, radius: float):
        self.mode = mode
        self.length = length
        self.start_x = start_state[0]
        self.start_y = start_state[1]
        self.start_psi = start_state[2]
        self.radius = radius

    def evaluate_2d(self, s: float) -> Tuple[float, float, float]:
        """Evaluate 2D position (x, y) and heading psi at distance s along segment."""
        s = np.clip(s, 0.0, self.length)
        if self.mode == 'S':
            x = self.start_x + s * np.cos(self.start_psi)
            y = self.start_y + s * np.sin(self.start_psi)
            psi = self.start_psi
        elif self.mode == 'L':
            center_x = self.start_x - self.radius * np.sin(self.start_psi)
            center_y = self.start_y + self.radius * np.cos(self.start_psi)
            theta = self.start_psi - np.pi / 2.0 + (s / self.radius)
            x = center_x + self.radius * np.cos(theta)
            y = center_y + self.radius * np.sin(theta)
            psi = (self.start_psi + s / self.radius) % (2 * np.pi)
        elif self.mode == 'R':
            center_x = self.start_x + self.radius * np.sin(self.start_psi)
            center_y = self.start_y - self.radius * np.cos(self.start_psi)
            theta = self.start_psi + np.pi / 2.0 - (s / self.radius)
            x = center_x + self.radius * np.cos(theta)
            y = center_y + self.radius * np.sin(theta)
            psi = (self.start_psi - s / self.radius) % (2 * np.pi)
        else:
            raise ValueError(f"Unknown mode {self.mode}")
        return x, y, psi


class DubinsAirplaneTrajectory(Trajectory):
    """Dubins Airplane trajectory connecting 3D waypoints.

    Combines minimum-turn-radius horizontal Dubins maneuvers (LSL, RSR, LSR, RSL)
    with a coordinated vertical altitude profile.
    """

    def __init__(
        self,
        waypoints: List[Waypoint],
        min_turn_radius: float = 25.0,
        max_climb_angle: float = np.radians(20.0),
        default_speed: float = 15.0
    ):
        if len(waypoints) < 2:
            raise ValueError("At least 2 waypoints are required for Dubins trajectory.")
        self.waypoints = waypoints
        self.radius = float(min_turn_radius)
        self.max_climb_angle = float(max_climb_angle)
        self.default_speed = float(default_speed)

        self._segments: List[DubinsSegment] = []
        self._seg_cumulative_dist = [0.0]
        self._altitudes: List[Tuple[float, float, float, float]] = []  # (s_start, s_end, z_start, z_end)

        total_s = 0.0
        for i in range(len(waypoints) - 1):
            w1 = waypoints[i]
            w2 = waypoints[i+1]
            seg_list, seg_len = self._solve_dubins_2d(
                (w1.x, w1.y, w1.heading),
                (w2.x, w2.y, w2.heading),
                self.radius
            )
            s_start = total_s
            for s in seg_list:
                self._segments.append(s)
                total_s += s.length
                self._seg_cumulative_dist.append(total_s)
            self._altitudes.append((s_start, total_s, w1.z, w2.z))

        self._total_distance = total_s
        self._speed = default_speed
        self._total_duration = total_s / self._speed

    @property
    def duration(self) -> float:
        return self._total_duration

    def _solve_dubins_2d(
        self,
        start: Tuple[float, float, float],
        goal: Tuple[float, float, float],
        r: float
    ) -> Tuple[List[DubinsSegment], float]:
        """Calculates the shortest 2D Dubins path (LSL, RSR, LSR, RSL)."""
        x0, y0, psi0 = start
        x1, y1, psi1 = goal

        dx = x1 - x0
        dy = y1 - y0
        d = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        alpha = (psi0 - theta) % (2 * np.pi)
        beta = (psi1 - theta) % (2 * np.pi)

        best_word = None
        best_lengths = None
        best_cost = np.inf

        candidates = [
            self._dubins_lsl(alpha, beta, d, r),
            self._dubins_rsr(alpha, beta, d, r),
            self._dubins_lsr(alpha, beta, d, r),
            self._dubins_rsl(alpha, beta, d, r),
        ]

        for cand in candidates:
            if cand is not None:
                word, lengths, cost = cand
                if cost < best_cost:
                    best_cost = cost
                    best_word = word
                    best_lengths = lengths

        if best_word is None:
            straight_len = max(d, 0.01)
            seg = DubinsSegment('S', straight_len, np.array([x0, y0, psi0]), r)
            return [seg], straight_len

        curr_state = np.array([x0, y0, psi0])
        segments = []
        for char, length in zip(best_word, best_lengths):
            if length > 0.0001:
                seg = DubinsSegment(char, length, curr_state, r)
                segments.append(seg)
                end_x, end_y, end_psi = seg.evaluate_2d(length)
                curr_state = np.array([end_x, end_y, end_psi])

        return segments, float(best_cost)

    def _dubins_lsl(self, alpha, beta, d, r):
        p_sq = 2 + (d/r)**2 - 2*np.cos(alpha - beta) + 2*(d/r)*(np.sin(alpha) - np.sin(beta))
        if p_sq < 0:
            return None
        p = np.sqrt(p_sq)
        theta = np.arctan2(np.cos(beta) - np.cos(alpha), (d/r) + np.sin(alpha) - np.sin(beta))
        t = (-alpha + theta) % (2 * np.pi)
        q = (beta - theta) % (2 * np.pi)
        lengths = (t * r, p * r, q * r)
        return 'LSL', lengths, sum(lengths)

    def _dubins_rsr(self, alpha, beta, d, r):
        p_sq = 2 + (d/r)**2 - 2*np.cos(alpha - beta) - 2*(d/r)*(np.sin(alpha) - np.sin(beta))
        if p_sq < 0:
            return None
        p = np.sqrt(p_sq)
        theta = np.arctan2(np.cos(alpha) - np.cos(beta), (d/r) - np.sin(alpha) + np.sin(beta))
        t = (alpha - theta) % (2 * np.pi)
        q = (-beta + theta) % (2 * np.pi)
        lengths = (t * r, p * r, q * r)
        return 'RSR', lengths, sum(lengths)

    def _dubins_lsr(self, alpha, beta, d, r):
        p_sq = -2 + (d/r)**2 + 2*np.cos(alpha - beta) + 2*(d/r)*(np.sin(alpha) + np.sin(beta))
        if p_sq < 0:
            return None
        p = np.sqrt(p_sq)
        theta = np.arctan2(-np.cos(alpha) - np.cos(beta), (d/r) + np.sin(alpha) + np.sin(beta)) - np.arctan2(-2.0, p)
        t = (-alpha + theta) % (2 * np.pi)
        q = (-beta + theta) % (2 * np.pi)
        lengths = (t * r, p * r, q * r)
        return 'LSR', lengths, sum(lengths)

    def _dubins_rsl(self, alpha, beta, d, r):
        p_sq = -2 + (d/r)**2 + 2*np.cos(alpha - beta) + 2*(d/r)*(np.sin(alpha) + np.sin(beta))
        if p_sq < 0:
            return None
        p = np.sqrt(p_sq)
        theta = np.arctan2(np.cos(alpha) + np.cos(beta), (d/r) - np.sin(alpha) - np.sin(beta)) - np.arctan2(2.0, p)
        t = (alpha - theta) % (2 * np.pi)
        q = (beta - theta) % (2 * np.pi)
        lengths = (t * r, p * r, q * r)
        return 'RSL', lengths, sum(lengths)

    def _evaluate_at_dist(self, s: float) -> Tuple[np.ndarray, np.ndarray]:
        s = np.clip(s, 0.0, self._total_distance)
        if len(self._segments) == 0:
            return self.waypoints[0].position, np.zeros(3)

        cum = self._seg_cumulative_dist
        idx = np.searchsorted(cum, s, side='right') - 1
        idx = min(idx, len(self._segments) - 1)
        seg = self._segments[idx]
        seg_s = s - cum[idx]

        x, y, psi = seg.evaluate_2d(seg_s)

        z = self.waypoints[-1].z
        for (s_start, s_end, z_start, z_end) in self._altitudes:
            if s_start <= s <= s_end:
                span = max(s_end - s_start, 1e-6)
                frac = (s - s_start) / span
                z = z_start + frac * (z_end - z_start)
                break

        pos = np.array([x, y, z])
        vx = self._speed * np.cos(psi)
        vy = self._speed * np.sin(psi)
        vz = 0.0
        vel = np.array([vx, vy, vz])
        return pos, vel

    def position(self, t: Union[float, np.ndarray]) -> np.ndarray:
        t_arr = np.atleast_1d(t)
        s_arr = t_arr * self._speed
        positions = [self._evaluate_at_dist(s)[0] for s in s_arr]
        if np.isscalar(t) or (isinstance(t, np.ndarray) and t.ndim == 0):
            return positions[0]
        return np.array(positions)

    def velocity(self, t: Union[float, np.ndarray]) -> np.ndarray:
        t_arr = np.atleast_1d(t)
        s_arr = t_arr * self._speed
        velocities = [self._evaluate_at_dist(s)[1] for s in s_arr]
        if np.isscalar(t) or (isinstance(t, np.ndarray) and t.ndim == 0):
            return velocities[0]
        return np.array(velocities)
