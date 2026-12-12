"""Synthetic instance generator for tests, benchmarks and demos.

Real data (OpenStreetMap POIs, Flickr trajectories, ERA5 weather) plugs in through the same
``Problem`` interface; this generator exists so the algorithm can be tested and benchmarked
without network access.
"""

from __future__ import annotations

import math
import random

from .models import HOTEL_ID, POI, Config, Hotel, SafetyAlert, clip01
from .problem import Problem
from .travel import HaversineTravel
from .weather import Forecast, preset_forecast

CENTER = (35.0, 135.0)

# category -> (outdoor, duration range, open hour, close hour, sensitivity)
CATEGORIES: dict[str, tuple[bool, tuple[int, int], int, int, dict[str, float]]] = {
    "museum": (False, (60, 120), 9, 17, {}),
    "mall": (False, (45, 90), 10, 20, {}),
    "aquarium": (False, (60, 120), 9, 18, {}),
    "temple": (True, (30, 60), 8, 17, {"rain": 0.5, "wind": 0.2, "heat": 0.3, "uv": 0.2}),
    "park": (True, (45, 90), 6, 20, {"rain": 0.9, "wind": 0.4, "heat": 0.5, "uv": 0.3}),
    "viewpoint": (True, (30, 60), 6, 21, {"rain": 0.9, "wind": 0.6, "heat": 0.3, "uv": 0.3}),
    "beach": (True, (60, 150), 8, 19, {"rain": 1.0, "wind": 0.6, "heat": 0.3, "uv": 0.5}),
    "hike": (True, (90, 180), 7, 18, {"rain": 0.8, "wind": 0.5, "heat": 0.7, "uv": 0.4}),
}
CATEGORY_NAMES = list(CATEGORIES)


def make_instance(
    n_pois: int = 20,
    seed: int = 0,
    mode: str = "car",
    weather: str | Forecast = "mixed",
    city_km: float = 12.0,
    config: Config | None = None,
    with_alert: bool = False,
    n_mandatory: int = 0,
) -> Problem:
    """Create a random but reproducible one-day instance around a fictional city centre."""
    rng = random.Random(seed)
    lat0, lon0 = CENTER
    dlat = city_km / 111.0
    dlon = city_km / (111.0 * math.cos(math.radians(lat0)))
    prefs = {c: rng.random() for c in CATEGORY_NAMES}
    cfg = config or Config()

    pois: list[POI] = []
    for i in range(n_pois):
        cat = CATEGORY_NAMES[rng.randrange(len(CATEGORY_NAMES))]
        outdoor, (dmin, dmax), oh, ch, sens = CATEGORIES[cat]
        # slightly clustered layout: mixture of a central and a spread-out distribution
        spread = 0.35 if rng.random() < 0.6 else 1.0
        lat = lat0 + rng.gauss(0, 1) * dlat * 0.5 * spread
        lon = lon0 + rng.gauss(0, 1) * dlon * 0.5 * spread
        duration = rng.randrange(dmin, dmax + 1, 15)
        open_min = oh * 60 + rng.choice([0, 0, 30])
        close_min = max(open_min + duration + 30, ch * 60)
        pois.append(
            POI(
                id=f"p{i:02d}",
                name=f"{cat.title()} {i:02d}",
                lat=lat,
                lon=lon,
                quality=clip01(rng.betavariate(2.5, 2.0)),
                user_match=clip01(0.25 + 0.6 * prefs[cat] + rng.gauss(0, 0.08)),
                category_fit=clip01(prefs[cat]),
                open_min=open_min,
                close_min=close_min,
                duration_min=duration,
                outdoor=outdoor,
                sensitivity=dict(sens),
                mandatory=i < n_mandatory,
                category=cat,
            )
        )
    hotel = Hotel(lat0 + rng.gauss(0, 0.1) * dlat, lon0 + rng.gauss(0, 0.1) * dlon, "Hotel")
    coords = {HOTEL_ID: (hotel.lat, hotel.lon)}
    coords.update({q.id: (q.lat, q.lon) for q in pois})
    fc = preset_forecast(weather) if isinstance(weather, str) else weather
    alerts = [SafetyAlert(15 * 60, 18 * 60, issued_min=8 * 60, label="storm")] if with_alert else []
    return Problem(
        hotel=hotel,
        pois=pois,
        travel=HaversineTravel(coords, mode),
        forecast=fc,
        config=cfg,
        alerts=alerts,
    )


def small_demo() -> Problem:
    """A 12-POI instance used by ``whadro demo``."""
    return make_instance(12, seed=7, mode="car", weather="mixed")
