"""Weather model: scenarios, ensemble forecast, compatibility and risk-adjusted scores."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .models import FACTORS, POI, Config, clip01

HOURS = 24


def phi(x: float, sharpness: float) -> float:
    """Saturating response of a normalised intensity x in [0, 1]; maps [0, 1] onto [0, 1]."""
    x = clip01(x)
    if sharpness <= 1e-9:
        return x
    return (1.0 - math.exp(-sharpness * x)) / (1.0 - math.exp(-sharpness))


@dataclass
class WeatherScenario:
    """One possible weather day: hourly intensities in [0, 1] for each factor."""

    probability: float = 1.0
    hourly: dict[str, list[float]] = field(default_factory=dict)
    label: str = ""

    def __post_init__(self) -> None:
        if self.probability < 0:
            raise ValueError("scenario probability must be non-negative")
        clean: dict[str, list[float]] = {}
        for k, arr in self.hourly.items():
            if k not in FACTORS:
                raise ValueError(f"unknown weather factor {k!r}")
            if len(arr) != HOURS:
                raise ValueError(f"hourly[{k!r}] must have {HOURS} values")
            clean[k] = [clip01(float(x)) for x in arr]
        self.hourly = clean

    def intensity(self, factor: str, hour: int) -> float:
        arr = self.hourly.get(factor)
        if arr is None:
            return 0.0
        return arr[min(HOURS - 1, max(0, hour))]


@dataclass
class Forecast:
    """An ensemble forecast: weighted weather scenarios (probabilities are normalised)."""

    scenarios: list[WeatherScenario]

    def __post_init__(self) -> None:
        if not self.scenarios:
            raise ValueError("a forecast needs at least one scenario")
        total = sum(s.probability for s in self.scenarios)
        if total <= 0:
            raise ValueError("scenario probabilities must sum to a positive number")
        self.scenarios = [replace(s, probability=s.probability / total) for s in self.scenarios]

    @classmethod
    def clear(cls) -> Forecast:
        return cls([WeatherScenario(1.0, {}, "clear")])

    def mean_scenario(self) -> WeatherScenario:
        hourly = {
            f: [
                sum(s.probability * s.intensity(f, h) for s in self.scenarios) for h in range(HOURS)
            ]
            for f in FACTORS
        }
        return WeatherScenario(1.0, hourly, "mean")

    def collapsed(self) -> Forecast:
        """Deterministic forecast: the probability-weighted mean (used for ablations)."""
        return Forecast([self.mean_scenario()])

    def condition_on(
        self, observed: WeatherScenario, upto_hour: int, sigma: float = 0.15
    ) -> Forecast:
        """Nowcast update: overwrite hours <= upto_hour with observations and re-weight
        scenarios by how well they matched what was observed so far."""
        upto = min(HOURS - 1, upto_hour)
        if upto < 0:
            return self
        logw = []
        for s in self.scenarios:
            sse = 0.0
            for f in FACTORS:
                for h in range(upto + 1):
                    d = s.intensity(f, h) - observed.intensity(f, h)
                    sse += d * d
            logw.append(math.log(max(s.probability, 1e-300)) - sse / (2 * sigma * sigma))
        m = max(logw)
        new = []
        for s, lw in zip(self.scenarios, logw, strict=True):
            hourly = {
                f: [
                    observed.intensity(f, h) if h <= upto else s.intensity(f, h)
                    for h in range(HOURS)
                ]
                for f in FACTORS
            }
            new.append(WeatherScenario(math.exp(lw - m), hourly, s.label))
        return Forecast(new)


def cvar_lower(values: list[float], probs: list[float], alpha: float) -> float:
    """Expected value of the worst ``alpha`` probability mass (lower-tail CVaR of a gain)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    need = alpha
    acc = 0.0
    total = 0.0
    for i in order:
        take = min(probs[i], need - acc)
        if take <= 0:
            break
        total += take * values[i]
        acc += take
        if acc >= alpha - 1e-12:
            break
    return total / alpha


class ScoreModel:
    """Risk-adjusted, weather-dependent POI scores S~_i(t).

    S~ = R * ((1 - lambda) * E[W] + lambda * CVaR_alpha[W]) where W is the product over weather
    factors of (1 - sensitivity * phi(intensity)), averaged over the visit window.
    """

    def __init__(self, forecast: Forecast, config: Config):
        self.forecast = forecast
        self.cfg = config
        self._hourly: dict[str, list[list[float]]] = {}
        self._memo: dict[tuple[str, int], float] = {}
        self._exp: dict[tuple[str, int], float] = {}

    def base(self, poi: POI) -> float:
        c = self.cfg
        return (
            c.w_quality * poi.quality + c.w_match * poi.user_match + c.w_category * poi.category_fit
        )

    def _hourly_compat(self, poi: POI) -> list[list[float]]:
        cached = self._hourly.get(poi.id)
        if cached is not None:
            return cached
        sharp = self.cfg.response_sharpness
        out = []
        for sc in self.forecast.scenarios:
            arr = []
            for h in range(HOURS):
                w = 1.0
                for k, sig in poi.sensitivity.items():
                    if sig > 0:
                        w *= 1.0 - sig * phi(sc.intensity(k, h), sharp)
                arr.append(w)
            out.append(arr)
        self._hourly[poi.id] = out
        return out

    @staticmethod
    def _bucket(start: float) -> int:
        return max(0, int(start)) // 5

    def per_scenario_compat(self, poi: POI, start: float) -> list[float]:
        """Mean weather compatibility over the visit window, one value per scenario."""
        s = self._bucket(start) * 5
        e = s + poi.duration_min
        hourly = self._hourly_compat(poi)
        res = []
        for arr in hourly:
            tot = 0.0
            for h in range(min(HOURS - 1, s // 60), min(HOURS - 1, int((e - 1e-9) // 60)) + 1):
                overlap = min(e, (h + 1) * 60) - max(s, h * 60)
                if h == HOURS - 1:  # everything after 23:00 uses the last hour
                    overlap = e - max(s, h * 60)
                tot += max(0.0, overlap) * arr[h]
            res.append(tot / poi.duration_min)
        return res

    def compat(self, poi: POI, start: float) -> float:
        """Risk-adjusted compatibility W~ in [0, 1] (CVaR blend over scenarios)."""
        if not poi.sensitivity:
            return 1.0
        key = (poi.id, self._bucket(start))
        v = self._memo.get(key)
        if v is None:
            ws = self.per_scenario_compat(poi, start)
            probs = [sc.probability for sc in self.forecast.scenarios]
            mean = sum(p * w for p, w in zip(probs, ws, strict=True))
            lam = self.cfg.risk_aversion
            if lam > 0:
                v = (1 - lam) * mean + lam * cvar_lower(ws, probs, self.cfg.cvar_alpha)
            else:
                v = mean
            self._memo[key] = v
        return v

    def expected_compat(self, poi: POI, start: float) -> float:
        """Plain expected compatibility E[W] (no risk adjustment); used for reporting."""
        if not poi.sensitivity:
            return 1.0
        key = (poi.id, self._bucket(start))
        v = self._exp.get(key)
        if v is None:
            ws = self.per_scenario_compat(poi, start)
            v = sum(sc.probability * w for sc, w in zip(self.forecast.scenarios, ws, strict=True))
            self._exp[key] = v
        return v

    def score(self, poi: POI, start: float) -> float:
        """Risk-adjusted score S~_i(start)."""
        return self.base(poi) * self.compat(poi, start)


# --------------------------------------------------------------------------------------
# Presets used by the generator, the CLI demo and the tools layer
# --------------------------------------------------------------------------------------


def _diurnal(peak_hour: float = 14.0, width: float = 4.5) -> list[float]:
    return [math.exp(-(((h + 0.5) - peak_hour) ** 2) / (2 * width**2)) for h in range(HOURS)]


def make_scenario(
    probability: float,
    rain: tuple[int, int, float] | None = None,
    heat: float = 0.0,
    uv: float = 0.0,
    wind_from_rain: float = 0.5,
    label: str = "",
) -> WeatherScenario:
    """Build a scenario with an optional rain event ``(start_hour, end_hour, intensity)``."""
    rain_arr = [0.0] * HOURS
    if rain is not None:
        a, b, level = rain
        for h in range(max(0, a), min(HOURS, b)):
            rain_arr[h] = level
    day = _diurnal()
    heat_arr = [heat * d for d in day]
    uv_arr = [uv * d * (1.0 - 0.7 * r) for d, r in zip(day, rain_arr, strict=True)]
    wind_arr = [wind_from_rain * r for r in rain_arr]
    return WeatherScenario(
        probability,
        {"rain": rain_arr, "wind": wind_arr, "heat": heat_arr, "uv": uv_arr},
        label,
    )


PRESETS = ("clear", "light_rain", "heavy_rain", "hot", "mixed")


def preset_forecast(name: str) -> Forecast:
    """Named ensemble forecasts for demos, tests and benchmarks."""
    if name == "clear":
        return Forecast([make_scenario(1.0, None, 0.1, 0.4, label="clear")])
    if name == "light_rain":
        return Forecast([make_scenario(1.0, (12, 20, 0.25), 0.0, 0.2, label="light rain")])
    if name == "heavy_rain":
        return Forecast([make_scenario(1.0, (11, 21, 0.85), 0.0, 0.0, label="heavy rain")])
    if name == "hot":
        return Forecast([make_scenario(1.0, None, 0.9, 0.9, label="hot")])
    if name == "mixed":
        return Forecast(
            [
                make_scenario(0.35, None, 0.2, 0.6, label="dry"),
                make_scenario(0.25, (14, 18, 0.7), 0.1, 0.2, label="afternoon shower"),
                make_scenario(0.15, (9, 12, 0.6), 0.1, 0.2, label="morning shower"),
                make_scenario(0.15, (9, 20, 0.3), 0.0, 0.1, label="light rain all day"),
                make_scenario(0.10, (16, 21, 0.95), 0.0, 0.0, label="late storm"),
            ]
        )
    raise ValueError(f"unknown weather preset {name!r}; choose one of {PRESETS}")


def forecast_from_dict(data: dict) -> Forecast:
    """Parse ``{"scenarios": [{"probability": p, "hourly": {"rain": [24 floats], ...}}]}``."""
    scs = data.get("scenarios")
    if not scs:
        raise ValueError("weather needs a non-empty 'scenarios' list")
    return Forecast(
        [
            WeatherScenario(
                float(s.get("probability", 1.0)), s.get("hourly", {}), str(s.get("label", ""))
            )
            for s in scs
        ]
    )
