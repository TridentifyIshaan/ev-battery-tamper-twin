"""Canonical schema every dataset adapter must produce."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TrustTier(str, Enum):
    """Which experiments a dataset is allowed to participate in.

    The physics model (M1) is only a valid trust anchor if the data that
    calibrates it never carries injected attacks. Enforcing that here, rather
    than by convention, is what keeps the security result from being circular.
    See README.md Section 4 ("The Two Independent Judges Principle") and
    Section 5 ("Universal Dataset Corpus & Strict Trust Tiers").
    """

    CALIBRATION = "T"   # calibrates M1. Quarantined from all attack simulation.
    FIELD = "F"         # stands in for live telemetry. The attack simulator runs here.
    VALIDATION = "V"    # held-out evaluation for M2 / M3.
    CONTROL = "C"       # genuine degradation that must NOT be flagged as an attack.
    TRANSFER = "X"      # non-Li chemistries, reported separately.


#: Columns every adapter returns, in this order. Missing channels are all-NaN
#: rather than absent, so downstream code can rely on the shape.
CANONICAL_COLUMNS = [
    "time_s",         # seconds since start of test
    "voltage_V",      # volts
    "current_A",      # amps, positive = charge
    "temperature_C",  # degrees celsius
    "capacity_Ah",    # amp-hours
    "cycle_index",    # integer cycle number
]

#: Channels only some labs record. Absent from CANONICAL_COLUMNS because most
#: datasets cannot supply them; adapters append them when the capability flag
#: says the data is there. Guard on `Capabilities`, never on column presence.
OPTIONAL_COLUMNS = [
    "expansion_mm",       # Michigan Expansion: cell thickness change
    "ambient_C",          # separate from cell temperature where both exist
]


@dataclass(frozen=True)
class Capabilities:
    """What a dataset physically supports.

    M1's thermal sub-model cannot run without temperature; asking for it on
    HUST or Tongji is a bug, not a degraded result. Adapters declare this so
    the caller can check before building a model that needs a channel.
    """

    temperature: bool = False
    measured_ir: bool = False
    eis: bool = False
    dynamic_load: bool = False   # drive cycle / random walk rather than CC-CV
    expansion: bool = False      # mechanical swelling, Michigan Expansion only


@dataclass(frozen=True)
class CellRef:
    """Addresses one cell within one dataset."""

    dataset_id: str
    cell_id: str
    paths: tuple[str, ...] = field(default_factory=tuple)
    group_id: str | None = None   # Farasis: split on this, not cell_id
    meta: dict = field(default_factory=dict)

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.dataset_id}/{self.cell_id}"
