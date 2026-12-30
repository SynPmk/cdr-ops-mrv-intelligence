"""Input validation and lightweight outlier flags for the demo dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "date",
    "captured_co2_tonnes",
    "electricity_mwh",
    "process_emissions_tco2e",
    "uptime_fraction",
    "ambient_temp_c",
}
NON_NEGATIVE_COLUMNS = (
    "captured_co2_tonnes",
    "electricity_mwh",
    "process_emissions_tco2e",
)


def validate_operations_data(frame: pd.DataFrame) -> list[str]:
    """Return human-readable validation errors; an empty list means no errors found."""
    if frame.empty:
        return ["Dataset is empty."]

    missing_columns = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing_columns:
        return [f"Missing required columns: {', '.join(missing_columns)}."]

    issues: list[str] = []
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        issues.append("Date contains missing or unparseable values.")
    else:
        if dates.duplicated().any():
            issues.append("Date contains duplicate records.")
        if not dates.is_monotonic_increasing:
            issues.append("Dates are not in chronological order.")

    numeric_columns = [
        "captured_co2_tonnes",
        "electricity_mwh",
        "process_emissions_tco2e",
        "uptime_fraction",
        "ambient_temp_c",
    ]
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            issues.append(f"{column} contains missing, non-numeric, or non-finite values.")
            continue
        if column in NON_NEGATIVE_COLUMNS and (values < 0).any():
            issues.append(f"{column} contains negative values.")
        if column == "uptime_fraction" and ((values < 0) | (values > 1)).any():
            issues.append("uptime_fraction must be between 0 and 1.")

    return issues


def flag_capture_outliers(
    values: pd.Series, threshold: float = 3.5
) -> pd.Series:
    """Flag robust median-absolute-deviation outliers, not confirmed process faults."""
    numeric_values = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    numeric = pd.Series(numeric_values, index=values.index, name=values.name)
    flags = pd.Series(False, index=values.index, name="potential_outlier")
    finite_mask = np.isfinite(numeric_values)
    finite = numeric[finite_mask]
    if len(finite) < 5:
        return flags

    median = float(finite.median())
    median_absolute_deviation = float((finite - median).abs().median())
    if median_absolute_deviation == 0:
        return (numeric.ne(median) & finite_mask).fillna(False).rename(
            "potential_outlier"
        )

    modified_z_score = 0.6745 * (numeric - median) / median_absolute_deviation
    return (modified_z_score.abs() > threshold).fillna(False).rename(
        "potential_outlier"
    )
