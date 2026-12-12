"""Travel-time models. All models are FIFO: leaving later never means arriving earlier."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Protocol

EARTH_RADIUS_KM = 6371.0088

MODE_SPEED_KMH = {"walk": 4.5, "bike": 14.0, "car": 32.0, "transit": 20.0}
MODE_OVERHEAD_MIN = {"walk": 0.0, "bike": 1.0, "car": 3.0, "transit": 6.0}
ROAD_DETOUR = 1.3  # road distance / straight-line distance

# (start_min, end_min, speed factor); the last interval extends to infinity.
RUSH_PROFILE = [
    (0, 420, 1.0),
    (420, 540, 0.65),
    (540, 960, 0.9),
    (960, 1140, 0.6),
    (1140, 1440, 1.0),
]
MILD_PROFILE = [
    (0, 420, 1.0),
    (420, 540, 0.85),
    (540, 960, 0.95),
    (960, 1140, 0.8),
    (1140, 1440, 1.0),
]
DEFAULT_PROFILES = {"car": RUSH_PROFILE, "transit": MILD_PROFILE, "walk": None, "bike": None}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


class TravelModel(Protocol):
    def minutes(self, i: str, j: str, depart: float) -> float: ...

    def km(self, i: str, j: str) -> float: ...


class HaversineTravel:
    """Straight-line distance times a detour factor, with a piecewise-constant speed profile.

    This is a stand-in for road-network routing. For real routes pass a ``MatrixTravel`` built
    from OSRM/Valhalla results instead.
    """

    def __init__(
        self,
        coords: Mapping[str, tuple[float, float]],
        mode: str = "walk",
        profile: Sequence[tuple[float, float, float]] | None = None,
        detour: float = ROAD_DETOUR,
        speed_kmh: float | None = None,
        overhead_min: float | None = None,
    ):
        if mode not in MODE_SPEED_KMH:
            raise ValueError(f"unknown travel mode {mode!r}; choose from {sorted(MODE_SPEED_KMH)}")
        self.coords = dict(coords)
        self.mode = mode
        self.profile = list(profile) if profile is not None else DEFAULT_PROFILES[mode]
        self.detour = detour
        self.speed = speed_kmh if speed_kmh is not None else MODE_SPEED_KMH[mode]
        self.overhead = MODE_OVERHEAD_MIN[mode] if overhead_min is None else overhead_min
        self._km: dict[tuple[str, str], float] = {}

    def km(self, i: str, j: str) -> float:
        if i == j:
            return 0.0
        key = (i, j)
        v = self._km.get(key)
        if v is None:
            a, b = self.coords[i], self.coords[j]
            v = haversine_km(a[0], a[1], b[0], b[1]) * self.detour
            self._km[key] = v
            self._km[(j, i)] = v
        return v

    def _factor(self, t: float) -> tuple[float, float]:
        if not self.profile:
            return 1.0, math.inf
        for _start, b, f in self.profile:
            if t < b:
                return f, b
        a, b, f = self.profile[-1]
        return f, math.inf

    def minutes(self, i: str, j: str, depart: float) -> float:
        if i == j:
            return 0.0
        remaining = self.km(i, j)
        t = depart
        base_per_min = self.speed / 60.0
        guard = 0
        while remaining > 1e-12:
            f, end = self._factor(t)
            v = max(1e-9, base_per_min * f)
            can = v * (end - t)
            if can >= remaining:
                t += remaining / v
                remaining = 0.0
            else:
                remaining -= can
                t = end
            guard += 1
            if guard > 1000:
                raise RuntimeError("travel-time integration did not terminate")
        return (t - depart) + self.overhead


class MatrixTravel:
    """Static travel times and distances, e.g. from an OSRM or Valhalla table response."""

    def __init__(
        self,
        ids: Sequence[str],
        minutes: Sequence[Sequence[float]],
        km: Sequence[Sequence[float]] | None = None,
    ):
        n = len(ids)
        if len(minutes) != n or any(len(r) != n for r in minutes):
            raise ValueError("minutes must be an n x n matrix matching ids")
        if km is not None and (len(km) != n or any(len(r) != n for r in km)):
            raise ValueError("km must be an n x n matrix matching ids")
        self.ids = list(ids)
        index = {k: i for i, k in enumerate(self.ids)}
        if len(index) != n:
            raise ValueError("ids must be unique")
        self._idx = index
        self._min = [[float(x) for x in row] for row in minutes]
        self._km = [[float(x) for x in row] for row in km] if km is not None else None

    def minutes(self, i: str, j: str, depart: float) -> float:
        if i == j:
            return 0.0
        return self._min[self._idx[i]][self._idx[j]]

    def km(self, i: str, j: str) -> float:
        if i == j:
            return 0.0
        if self._km is not None:
            return self._km[self._idx[i]][self._idx[j]]
        return self._min[self._idx[i]][self._idx[j]] * 0.5  # rough fallback, 30 km/h


class ScaledTravel:
    """Wraps a model and multiplies leg times by a constant (planner belief after a delay)."""

    def __init__(self, base: TravelModel, scale: float):
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.base = base
        self.scale = scale

    def minutes(self, i: str, j: str, depart: float) -> float:
        return self.base.minutes(i, j, depart) * self.scale

    def km(self, i: str, j: str) -> float:
        return self.base.km(i, j)


class NoisyTravel:
    """'Reality' for the replay harness: deterministic log-normal noise plus congestion windows.

    ``incidents`` is a list of ``(start_min, end_min, multiplier)``; a leg departing inside a
    window is multiplied. Noise depends only on (seed, i, j, hour), so replays are reproducible.
    """

    def __init__(
        self,
        base: TravelModel,
        sigma: float = 0.15,
        seed: int = 0,
        incidents: Sequence[tuple[float, float, float]] = (),
    ):
        self.base = base
        self.sigma = sigma
        self.seed = seed
        self.incidents = list(incidents)

    def factor(self, i: str, j: str, depart: float) -> float:
        rng = random.Random(f"{self.seed}|{i}|{j}|{int(depart // 60)}")
        f = math.exp(rng.gauss(0.0, self.sigma)) if self.sigma > 0 else 1.0
        for a, b, m in self.incidents:
            if a <= depart < b:
                f *= m
        return f

    def minutes(self, i: str, j: str, depart: float) -> float:
        return self.base.minutes(i, j, depart) * self.factor(i, j, depart)

    def km(self, i: str, j: str) -> float:
        return self.base.km(i, j)
