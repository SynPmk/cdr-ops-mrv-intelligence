"""Generate deterministic, clearly synthetic daily operations data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_demo_data(days: int = 730, seed: int = 7) -> pd.DataFrame:
    """Return a reproducible daily dataset; no measured or company data is used."""
    if days < 30:
        raise ValueError("days must be at least 30")

    rng = np.random.default_rng(seed)
    date = pd.date_range("2024-01-01", periods=days, freq="D")
    day_number = np.arange(days)

    uptime = np.clip(rng.normal(0.94, 0.035, days), 0.72, 1.0)
    for outage_start in range(75, days, 150):
        outage_end = min(outage_start + 3, days)
        uptime[outage_start:outage_end] *= rng.uniform(0.25, 0.55)

    seasonal_factor = 1 + 0.06 * np.sin(2 * np.pi * day_number / 365.25)
    capacity_tonnes_per_day = 100 + 0.012 * day_number
    captured = np.maximum(
        0,
        capacity_tonnes_per_day * seasonal_factor * uptime
        + rng.normal(0, 3.5, days),
    )
    electricity = np.maximum(
        0.1,
        captured * rng.normal(0.42, 0.018, days) + rng.normal(1.5, 0.3, days),
    )
    process_emissions = np.maximum(
        0,
        captured * rng.normal(0.025, 0.003, days) + rng.normal(0.15, 0.05, days),
    )
    ambient_temperature = (
        16
        + 9 * np.sin(2 * np.pi * (day_number - 80) / 365.25)
        + rng.normal(0, 2.0, days)
    )

    return pd.DataFrame(
        {
            "date": date,
            "captured_co2_tonnes": captured.round(3),
            "electricity_mwh": electricity.round(3),
            "process_emissions_tco2e": process_emissions.round(3),
            "uptime_fraction": uptime.round(4),
            "ambient_temp_c": ambient_temperature.round(2),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a reproducible synthetic CDR operations CSV."
    )
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("demo_operations.csv"))
    args = parser.parse_args()

    frame = generate_demo_data(days=args.days, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Wrote {len(frame)} synthetic rows to {args.output}")


if __name__ == "__main__":
    main()
