"""Hand-built instances with exactly known travel times."""

from whadro import POI, Config, Forecast, Hotel, Problem
from whadro.models import HOTEL_ID
from whadro.travel import MatrixTravel


def line_problem(pois, minutes=10.0, config=None, forecast=None, **kw):
    """Hotel plus POIs; every pair of distinct nodes is ``minutes`` apart."""
    ids = [HOTEL_ID] + [q.id for q in pois]
    n = len(ids)
    mat = [[0.0 if i == j else float(minutes) for j in range(n)] for i in range(n)]
    return Problem(
        hotel=Hotel(0.0, 0.0),
        pois=list(pois),
        travel=MatrixTravel(ids, mat, mat),
        forecast=forecast or Forecast.clear(),
        config=config or Config(),
        **kw,
    )


def poi(pid, **kw):
    base = dict(
        name=pid,
        lat=0.0,
        lon=0.0,
        quality=0.8,
        user_match=0.8,
        category_fit=0.8,
        open_min=540,
        close_min=1080,
        duration_min=60,
    )
    base.update(kw)
    return POI(id=pid, **base)
