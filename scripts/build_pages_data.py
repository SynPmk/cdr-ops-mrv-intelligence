"""Build the static GitHub Pages payload from the reproducible demo pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cdr_mrv.forecasting import evaluate_capture_forecast
from cdr_mrv.quality import flag_capture_outliers, validate_operations_data
from cdr_mrv.synthetic import generate_demo_data


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "demo-data.json"


def build_payload() -> dict[str, object]:
    seed = 7
    frame = generate_demo_data(days=730, seed=seed)
    validation_issues = validate_operations_data(frame)
    if validation_issues:
        raise RuntimeError(
            "Synthetic data failed validation: " + "; ".join(validation_issues)
        )

    evaluation = evaluate_capture_forecast(frame)
    observations = []
    for row in frame.itertuples(index=False):
        observations.append(
            {
                "date": row.date.strftime("%Y-%m-%d"),
                "captured_co2_tonnes": float(row.captured_co2_tonnes),
                "electricity_mwh": float(row.electricity_mwh),
                "process_emissions_tco2e": float(row.process_emissions_tco2e),
                "uptime_fraction": float(row.uptime_fraction),
            }
        )

    predictions = []
    for row in evaluation.predictions.itertuples(index=False):
        predictions.append(
            {
                "date": pd.Timestamp(row.date).strftime("%Y-%m-%d"),
                "actual": float(row.actual),
                "random_forest": float(row.random_forest),
                "lag_7_baseline": float(row.lag_7_baseline),
            }
        )

    return {
        "synthetic_only": True,
        "generator": {"seed": seed, "days": len(frame)},
        "quality": {
            "validation_errors": validation_issues,
            "potential_capture_outliers": int(
                flag_capture_outliers(frame["captured_co2_tonnes"]).sum()
            ),
        },
        "forecast": {
            "train_end": evaluation.train_end.strftime("%Y-%m-%d"),
            "test_start": evaluation.test_start.strftime("%Y-%m-%d"),
            "test_end": evaluation.test_end.strftime("%Y-%m-%d"),
            "model_mae": evaluation.model_mae,
            "model_rmse": evaluation.model_rmse,
            "baseline_mae": evaluation.baseline_mae,
            "baseline_rmse": evaluation.baseline_rmse,
            "predictions": predictions,
        },
        "observations": observations,
    }


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(build_payload(), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Wrote synthetic GitHub Pages data to {OUTPUT}")


if __name__ == "__main__":
    main()
