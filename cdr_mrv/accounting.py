"""Transparent scenario arithmetic; this is not a verified removal method."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AccountingResult:
    gross_capture_tco2: float
    retention_fraction: float
    retained_capture_tco2: float
    process_emissions_tco2e: float
    electricity_mwh: float
    grid_factor_tco2e_per_mwh: float
    grid_emissions_tco2e: float
    net_removal_tco2e: float


def calculate_net_removal(
    *,
    captured_co2_tonnes: float,
    process_emissions_tco2e: float,
    electricity_mwh: float,
    grid_factor_tco2e_per_mwh: float,
    retention_fraction: float,
) -> AccountingResult:
    """Calculate retained captured CO2 less configured direct and electricity emissions."""
    raw_values = {
        "captured_co2_tonnes": captured_co2_tonnes,
        "process_emissions_tco2e": process_emissions_tco2e,
        "electricity_mwh": electricity_mwh,
        "grid_factor_tco2e_per_mwh": grid_factor_tco2e_per_mwh,
        "retention_fraction": retention_fraction,
    }
    try:
        values = {name: float(value) for name, value in raw_values.items()}
    except (TypeError, ValueError) as error:
        raise ValueError("Accounting inputs must be numeric.") from error
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Accounting inputs must be finite.")
    for name in (
        "captured_co2_tonnes",
        "process_emissions_tco2e",
        "electricity_mwh",
        "grid_factor_tco2e_per_mwh",
    ):
        if values[name] < 0:
            raise ValueError(f"{name} cannot be negative.")
    if not 0 <= values["retention_fraction"] <= 1:
        raise ValueError("retention_fraction must be between 0 and 1.")

    retained_capture = (
        values["captured_co2_tonnes"] * values["retention_fraction"]
    )
    grid_emissions = (
        values["electricity_mwh"] * values["grid_factor_tco2e_per_mwh"]
    )
    net_removal = (
        retained_capture
        - values["process_emissions_tco2e"]
        - grid_emissions
    )
    return AccountingResult(
        gross_capture_tco2=values["captured_co2_tonnes"],
        retention_fraction=values["retention_fraction"],
        retained_capture_tco2=retained_capture,
        process_emissions_tco2e=values["process_emissions_tco2e"],
        electricity_mwh=values["electricity_mwh"],
        grid_factor_tco2e_per_mwh=values["grid_factor_tco2e_per_mwh"],
        grid_emissions_tco2e=grid_emissions,
        net_removal_tco2e=net_removal,
    )
