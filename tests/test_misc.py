import json

import pytest

from whadro import benchmark, regression
from whadro.cli import main as cli_main
from whadro.generators import make_instance
from whadro.openmeteo import fetch_open_meteo, from_open_meteo, normalise_hourly
from whadro.tool_schemas import TOOL_DEFINITIONS


def fake_response(rain_hour=15):
    n = 24
    return {
        "hourly": {
            "precipitation": [8.0 if h == rain_hour else 0.0 for h in range(n)],
            "wind_gusts_10m": [30.0] * n,
            "apparent_temperature": [33.0] * n,
            "uv_index": [5.5] * n,
        }
    }


def test_open_meteo_conversion():
    h = normalise_hourly(fake_response()["hourly"])
    assert h["rain"][15] == 1.0 and h["rain"][0] == 0.0
    assert h["wind"][0] == pytest.approx(0.25) and h["heat"][0] == pytest.approx(0.5)
    assert h["uv"][0] == pytest.approx(0.5)
    fc = from_open_meteo(fake_response(), n_members=5, seed=1)
    assert len(fc.scenarios) == 5
    with pytest.raises(ValueError):
        normalise_hourly({"precipitation": [0.0] * 24})


def test_open_meteo_fetch_uses_injected_fetcher():
    seen = []
    out = fetch_open_meteo(
        35.0, 135.0, "2026-12-13", fetcher=lambda url: seen.append(url) or {"ok": 1}
    )
    assert out == {"ok": 1} and "start_date=2026-12-13" in seen[0] and "latitude=35.0000" in seen[0]


def test_generator_is_reproducible_and_valid():
    a, b = make_instance(10, seed=3), make_instance(10, seed=3)
    assert [(q.id, q.lat, q.lon) for q in a.pois] == [(q.id, q.lat, q.lon) for q in b.pois]
    assert any(q.outdoor for q in make_instance(30, seed=1).pois)


@pytest.fixture(scope="module")
def smoke_results():
    return benchmark.run_benchmark("smoke")


def test_benchmark_structure_and_determinism(smoke_results):
    r = smoke_results
    assert set(r["quality"]["aggregate"]) == set(benchmark.METHODS)
    assert r["quality"]["aggregate"]["whadro_alns"]["feasible_rate"] == 1.0
    again = benchmark.run_benchmark("smoke")
    assert again["quality"]["aggregate"]["whadro_alns"]["mean_F"] == pytest.approx(
        r["quality"]["aggregate"]["whadro_alns"]["mean_F"]
    )
    assert r["exact"]["heuristic_beats_exact"] == 0


def test_write_results_and_regression_gate(smoke_results, tmp_path):
    paths = benchmark.write_results(smoke_results, tmp_path)
    assert all(p.exists() for p in paths.values())
    assert "WHADRO benchmark" in paths["summary"].read_text()
    base = regression.baseline_from_results(smoke_results)
    assert all(c.ok for c in regression.compare(smoke_results, base, 0.03))
    # a clearly degraded run must fail
    worse = json.loads(json.dumps(smoke_results, default=float))
    worse["quality"]["aggregate"]["whadro_alns"]["mean_F"] -= 5.0
    assert not all(c.ok for c in regression.compare(worse, base, 0.03))
    # CLI wiring
    res_path = paths["json"]
    base_path = tmp_path / "base.json"
    assert regression.run(str(res_path), str(base_path), 0.03, update_baseline=True) == 0
    assert cli_main(["check", "--results", str(res_path), "--baseline", str(base_path)]) == 0


def test_cli_demo_and_schema(capsys):
    assert cli_main(["demo", "--iterations", "100"]) == 0
    assert "objective" in capsys.readouterr().out
    assert cli_main(["schema"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == len(TOOL_DEFINITIONS)


def test_cli_plan_from_file(tmp_path, capsys):
    from .test_tools import SPEC

    f = tmp_path / "spec.json"
    f.write_text(json.dumps(SPEC))
    assert cli_main(["plan", str(f)]) == 0
    assert json.loads(capsys.readouterr().out)["stops"]
