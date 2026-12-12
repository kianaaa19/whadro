import math

import pytest

from whadro import Config, Forecast, WeatherScenario
from whadro.weather import ScoreModel, cvar_lower, make_scenario, phi, preset_forecast

from .helpers import poi


def test_phi_bounds_and_monotone():
    xs = [i / 20 for i in range(21)]
    ys = [phi(x, 3.0) for x in xs]
    assert ys[0] == pytest.approx(0.0) and ys[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(ys, ys[1:], strict=False))
    assert phi(0.5, 0.0) == 0.5


def test_cvar_toy_example():
    # worst 30% of mass: 0.1 @ 0.0, 0.2 @ 0.5 -> (0.1*0 + 0.2*0.5)/0.3
    v = cvar_lower([1.0, 0.0, 0.5], [0.7, 0.1, 0.2], 0.3)
    assert v == pytest.approx(0.1 / 0.3)
    assert cvar_lower([0.2, 0.8], [0.5, 0.5], 1.0) == pytest.approx(0.5)


def test_compat_in_unit_interval_and_indoor_is_one():
    fc = preset_forecast("mixed")
    sm = ScoreModel(fc, Config())
    indoor = poi("a")
    outdoor = poi("b", outdoor=True)
    for t in range(540, 1000, 37):
        assert sm.compat(indoor, t) == 1.0
        assert 0.0 <= sm.compat(outdoor, t) <= 1.0


def test_rain_lowers_outdoor_score_only():
    dry = Forecast([make_scenario(1.0)])
    wet = Forecast([make_scenario(1.0, rain=(0, 24, 0.9))])
    out = poi("o", outdoor=True)
    ind = poi("i")
    cfg = Config()
    assert ScoreModel(wet, cfg).score(out, 600) < ScoreModel(dry, cfg).score(out, 600)
    assert ScoreModel(wet, cfg).score(ind, 600) == ScoreModel(dry, cfg).score(ind, 600)


def test_risk_aversion_penalises_uncertain_outdoor_visits():
    fc = preset_forecast("mixed")
    out = poi("o", outdoor=True)
    neutral = ScoreModel(fc, Config(risk_aversion=0.0)).score(out, 15 * 60)
    averse = ScoreModel(fc, Config(risk_aversion=1.0)).score(out, 15 * 60)
    assert averse < neutral


def test_condition_on_reweights_and_overwrites():
    fc = Forecast(
        [
            make_scenario(0.5, rain=(9, 12, 0.8), label="am"),
            make_scenario(0.5, rain=(15, 18, 0.8), label="pm"),
        ]
    )
    observed = make_scenario(1.0, rain=(9, 12, 0.8))
    upd = fc.condition_on(observed, upto_hour=11)
    probs = {s.label: s.probability for s in upd.scenarios}
    assert probs["am"] > 0.95
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(s.intensity("rain", 10) == pytest.approx(0.8) for s in upd.scenarios)


def test_collapsed_forecast_is_probability_weighted_mean():
    fc = Forecast([make_scenario(0.25, rain=(10, 11, 1.0)), make_scenario(0.75)])
    assert fc.collapsed().scenarios[0].intensity("rain", 10) == pytest.approx(0.25)


def test_scenario_validation():
    with pytest.raises(ValueError):
        WeatherScenario(1.0, {"rain": [0.0] * 5})
    with pytest.raises(ValueError):
        WeatherScenario(1.0, {"snow": [0.0] * 24})
    assert math.isclose(sum(s.probability for s in preset_forecast("mixed").scenarios), 1.0)
