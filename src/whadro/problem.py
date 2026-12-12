"""The planning problem: everything the evaluator and the solvers need."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from .models import HOTEL_ID, POI, Config, Hotel, SafetyAlert
from .travel import TravelModel
from .weather import Forecast, ScoreModel


@dataclass
class Problem:
    """A one-day TD-OPTW instance anchored at a hotel.

    For replanning, ``start_node``/``start_time`` give the traveler's position and clock,
    ``pois`` holds only the not-yet-visited POIs, ``old_route`` is the previous remaining plan
    (for the stability penalty) and ``closed_ids`` are POIs known to be unavailable.
    """

    hotel: Hotel
    pois: list[POI]
    travel: TravelModel
    forecast: Forecast
    config: Config = field(default_factory=Config)
    alerts: list[SafetyAlert] = field(default_factory=list)
    start_node: str = HOTEL_ID
    start_time: float | None = None
    initial_active_min: float = 0.0
    break_available: bool = True
    old_route: list[str] | None = None
    closed_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        ids = [p.id for p in self.pois]
        if len(set(ids)) != len(ids):
            raise ValueError("POI ids must be unique")
        self._by_id: dict[str, POI] = {p.id: p for p in self.pois}
        self.scores = ScoreModel(self.forecast, self.config)

    @property
    def t0(self) -> float:
        return float(self.config.day_start_min if self.start_time is None else self.start_time)

    def poi(self, poi_id: str) -> POI:
        return self._by_id[poi_id]

    def replace(self, **changes) -> Problem:
        return dataclasses.replace(self, **changes)

    def without_weather(self) -> Problem:
        """Ablation: ignore weather in scores (official safety alerts are still respected)."""
        return self.replace(forecast=Forecast.clear())

    def deterministic_weather(self) -> Problem:
        """Ablation: plan against the mean forecast only (no uncertainty handling)."""
        return self.replace(forecast=self.forecast.collapsed())
