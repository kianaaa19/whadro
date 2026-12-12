"""Core data model for WHADRO v2: POIs, hotel, configuration and safety alerts."""

from __future__ import annotations

from dataclasses import dataclass, field

FACTORS = ("rain", "wind", "heat", "uv")
HOTEL_ID = "HOTEL"
BREAK = "__break__"
RESERVED_IDS = frozenset({HOTEL_ID, BREAK})
EPS = 1e-6

DEFAULT_OUTDOOR_SENSITIVITY = {"rain": 0.8, "wind": 0.4, "heat": 0.4, "uv": 0.2}


def clip01(x: float) -> float:
    """Clamp a number to the closed interval [0, 1]."""
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x)


@dataclass(frozen=True)
class Hotel:
    """The accommodation: start depot, end depot and optional mid-day rest stop."""

    lat: float
    lon: float
    name: str = "Hotel"


@dataclass(frozen=True, eq=False)
class POI:
    """A candidate point of interest.

    ``quality``, ``user_match`` and ``category_fit`` are normalised to [0, 1].
    ``sensitivity`` maps a weather factor (rain, wind, heat, uv) to a value in [0, 1]
    saying how much that factor spoils a visit. Indoor POIs normally have none.
    Times are minutes after midnight.
    """

    id: str
    name: str
    lat: float
    lon: float
    quality: float = 0.5
    user_match: float = 0.5
    category_fit: float = 0.5
    open_min: int = 540
    close_min: int = 1080
    duration_min: int = 60
    outdoor: bool = False
    sensitivity: dict[str, float] = field(default_factory=dict)
    mandatory: bool = False
    category: str = ""

    def __post_init__(self) -> None:
        if not self.id or self.id in RESERVED_IDS:
            raise ValueError(f"invalid POI id: {self.id!r}")
        for attr in ("quality", "user_match", "category_fit"):
            v = getattr(self, attr)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"POI {self.id}: {attr} must be in [0, 1], got {v}")
        if self.duration_min <= 0:
            raise ValueError(f"POI {self.id}: duration_min must be positive")
        if self.close_min <= self.open_min:
            raise ValueError(f"POI {self.id}: close_min must be after open_min")
        sens = dict(self.sensitivity)
        if self.outdoor and not sens:
            sens = dict(DEFAULT_OUTDOOR_SENSITIVITY)
        for k, v in sens.items():
            if k not in FACTORS:
                raise ValueError(f"POI {self.id}: unknown weather factor {k!r}")
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"POI {self.id}: sensitivity {k} must be in [0, 1]")
        object.__setattr__(self, "sensitivity", sens)


@dataclass(frozen=True)
class SafetyAlert:
    """An official weather alert. Outdoor POIs cannot be visited while it is active."""

    start_min: int
    end_min: int
    issued_min: int = 0
    label: str = ""

    def __post_init__(self) -> None:
        if self.end_min <= self.start_min:
            raise ValueError("alert end must be after start")

    def blocks(self, poi: POI, start: float, end: float) -> bool:
        return poi.outdoor and start < self.end_min and end > self.start_min


@dataclass(frozen=True)
class Config:
    """Planning parameters (see the paper draft, Section 3)."""

    day_start_min: int = 540
    day_end_min: int = 1140
    # base utility weights R = w_q Q + w_u U + w_c C  (must sum to 1)
    w_quality: float = 0.4
    w_match: float = 0.4
    w_category: float = 0.2
    # objective weights
    beta: float = 0.5  # travel time (per t_ref_min)
    rho: float = 0.1  # soft penalty (waiting time, per t_ref_min)
    mu: float = 0.0  # plan-stability penalty (used when replanning)
    kappa: float = 0.5  # weight of order inversions inside the stability measure
    t_ref_min: float = 60.0
    # weather uncertainty
    risk_aversion: float = 0.3  # lambda in the CVaR blend
    cvar_alpha: float = 0.3
    response_sharpness: float = 3.0  # saturation of the weather response phi
    # hotel break and fatigue
    allow_break: bool = True
    break_min: int = 60
    fatigue_limit_min: int = 360
    max_wait_min: int = 45
    mandatory_penalty: float = 5.0

    def __post_init__(self) -> None:
        if abs(self.w_quality + self.w_match + self.w_category - 1.0) > 1e-6:
            raise ValueError("w_quality + w_match + w_category must equal 1")
        if not 0.0 <= self.risk_aversion <= 1.0:
            raise ValueError("risk_aversion must be in [0, 1]")
        if not 0.0 < self.cvar_alpha <= 1.0:
            raise ValueError("cvar_alpha must be in (0, 1]")
        if self.day_end_min <= self.day_start_min:
            raise ValueError("day_end_min must be after day_start_min")
        if self.t_ref_min <= 0:
            raise ValueError("t_ref_min must be positive")
        if min(self.beta, self.rho, self.mu, self.kappa, self.mandatory_penalty) < 0:
            raise ValueError("objective weights must be non-negative")
