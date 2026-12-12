"""Convert Open-Meteo hourly forecasts into WHADRO weather scenarios.

``from_open_meteo`` parses the standard forecast response (``hourly`` with ``precipitation``,
``wind_gusts_10m``, ``apparent_temperature`` and ``uv_index``). ``fetch_open_meteo`` calls the
public API with an injectable fetcher so it can be mocked in tests. The live call is not part of
CI because it needs network access; check the field names against the current Open-Meteo docs
before relying on it.
"""

from __future__ import annotations

import json
import random
import urllib.parse
import urllib.request
from collections.abc import Callable

from .models import clip01
from .weather import Forecast, WeatherScenario

API_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_FIELDS = "precipitation,wind_gusts_10m,apparent_temperature,uv_index"


def normalise_hourly(hourly: dict, day_index: int = 0) -> dict[str, list[float]]:
    """Map raw units to [0, 1] intensities: 8 mm/h rain, 20-60 km/h gusts, 26-40 C, UV 11."""

    def day(key: str) -> list[float]:
        vals = hourly.get(key)
        if vals is None:
            raise ValueError(f"Open-Meteo response is missing hourly.{key}")
        chunk = vals[day_index * 24 : (day_index + 1) * 24]
        if len(chunk) != 24:
            raise ValueError(f"hourly.{key} does not cover a full day")
        return [0.0 if v is None else float(v) for v in chunk]

    return {
        "rain": [clip01(v / 8.0) for v in day("precipitation")],
        "wind": [clip01((v - 20.0) / 40.0) for v in day("wind_gusts_10m")],
        "heat": [clip01((v - 26.0) / 14.0) for v in day("apparent_temperature")],
        "uv": [clip01(v / 11.0) for v in day("uv_index")],
    }


def from_open_meteo(
    response: dict,
    day_index: int = 0,
    n_members: int = 1,
    noise: float = 0.15,
    seed: int = 0,
) -> Forecast:
    """Build a forecast from one deterministic response.

    With ``n_members > 1`` an ensemble is synthesised by perturbing the rain intensity and by
    shifting it by up to two hours. This is a stand-in for a real ensemble forecast.
    """
    base = normalise_hourly(response["hourly"], day_index)
    if n_members <= 1:
        return Forecast([WeatherScenario(1.0, base, "open-meteo")])
    rng = random.Random(seed)
    members = [WeatherScenario(1.0, base, "open-meteo")]
    for k in range(1, n_members):
        shift = rng.choice([-2, -1, 0, 1, 2])
        rain = [base["rain"][(h - shift) % 24] for h in range(24)]
        rain = [clip01(r * (1.0 + rng.gauss(0, noise))) for r in rain]
        members.append(WeatherScenario(1.0, {**base, "rain": rain}, f"member {k}"))
    return Forecast(members)


def fetch_open_meteo(
    lat: float,
    lon: float,
    date: str | None = None,
    fetcher: Callable[[str], dict] | None = None,
) -> dict:
    """Fetch the hourly forecast JSON (``date`` as YYYY-MM-DD limits the range to that day)."""
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly": HOURLY_FIELDS,
        "timezone": "auto",
    }
    if date:
        params["start_date"] = date
        params["end_date"] = date
    else:
        params["forecast_days"] = "1"
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    if fetcher is not None:
        return fetcher(url)
    with urllib.request.urlopen(url, timeout=20) as resp:  # noqa: S310 - fixed https URL
        return json.loads(resp.read().decode("utf-8"))
