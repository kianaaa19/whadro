import random

import pytest

from whadro.travel import HaversineTravel, MatrixTravel, NoisyTravel, ScaledTravel, haversine_km


def test_haversine_known_distance():
    # one degree of latitude is about 111.2 km
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.1)
    assert haversine_km(10, 20, 10, 20) == 0.0


@pytest.mark.parametrize("mode", ["walk", "bike", "car", "transit"])
def test_fifo_property(mode):
    tm = HaversineTravel({"a": (35.0, 135.0), "b": (35.1, 135.1)}, mode)
    rng = random.Random(1)
    for _ in range(200):
        t1 = rng.uniform(0, 1500)
        t2 = t1 + rng.uniform(0, 120)
        assert t1 + tm.minutes("a", "b", t1) <= t2 + tm.minutes("a", "b", t2) + 1e-9


def test_rush_hour_is_slower_for_cars():
    tm = HaversineTravel({"a": (35.0, 135.0), "b": (35.1, 135.1)}, "car")
    assert tm.minutes("a", "b", 8 * 60) > tm.minutes("a", "b", 12 * 60) * 0.99
    assert tm.minutes("a", "b", 17 * 60) > tm.minutes("a", "b", 22 * 60)


def test_unknown_mode_and_symmetry():
    with pytest.raises(ValueError):
        HaversineTravel({}, "teleport")
    tm = HaversineTravel({"a": (0, 0), "b": (0, 0.1)}, "walk")
    assert tm.km("a", "b") == tm.km("b", "a")
    assert tm.minutes("a", "a", 100) == 0.0


def test_matrix_and_scaled():
    m = MatrixTravel(["x", "y"], [[0, 5], [7, 0]], [[0, 1], [2, 0]])
    assert m.minutes("x", "y", 0) == 5 and m.minutes("y", "x", 0) == 7 and m.km("y", "x") == 2
    assert ScaledTravel(m, 2.0).minutes("x", "y", 0) == 10
    with pytest.raises(ValueError):
        MatrixTravel(["x"], [[0, 1]])


def test_noisy_travel_is_deterministic_and_applies_incidents():
    base = MatrixTravel(["x", "y"], [[0, 10], [10, 0]])
    a = NoisyTravel(base, sigma=0.2, seed=3, incidents=[(600, 700, 2.0)])
    b = NoisyTravel(base, sigma=0.2, seed=3, incidents=[(600, 700, 2.0)])
    assert a.minutes("x", "y", 650) == b.minutes("x", "y", 650)
    plain = NoisyTravel(base, sigma=0.2, seed=3)
    assert a.minutes("x", "y", 650) == pytest.approx(2.0 * plain.minutes("x", "y", 650))
