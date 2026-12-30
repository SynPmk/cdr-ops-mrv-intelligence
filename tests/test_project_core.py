import numpy as np
import pandas as pd
import pytest

from cdr_mrv.accounting import calculate_net_removal
from cdr_mrv.forecasting import evaluate_capture_forecast
from cdr_mrv.quality import flag_capture_outliers, validate_operations_data
from cdr_mrv.synthetic import generate_demo_data


def test_synthetic_generator_is_reproducible() -> None:
    pd.testing.assert_frame_equal(
        generate_demo_data(days=60, seed=18),
        generate_demo_data(days=60, seed=18),
    )


def test_data_validation_reports_bad_values_and_duplicate_dates() -> None:
    frame = generate_demo_data(days=45)
    frame.loc[2, "captured_co2_tonnes"] = -1
    frame.loc[3, "date"] = frame.loc[2, "date"]
    frame.loc[4, "uptime_fraction"] = 1.2

    issues = validate_operations_data(frame)

    assert any("negative values" in issue for issue in issues)
    assert any("duplicate records" in issue for issue in issues)
    assert any("between 0 and 1" in issue for issue in issues)


def test_capture_outlier_flag_does_not_label_typical_values() -> None:
    values = pd.Series([10.0] * 12 + [100.0])

    flags = flag_capture_outliers(values)

    assert flags.iloc[-1]
    assert not flags.iloc[:-1].any()


def test_capture_outlier_flag_handles_missing_values() -> None:
    values = pd.Series([10.0] * 12 + [100.0, pd.NA], dtype="Float64")

    flags = flag_capture_outliers(values)

    assert flags.iloc[-2]
    assert not flags.iloc[-1]


def test_data_validation_reports_missing_required_columns() -> None:
    issues = validate_operations_data(pd.DataFrame({"date": ["2024-01-01"]}))

    assert len(issues) == 1
    assert "Missing required columns" in issues[0]


def test_accounting_formula_applies_retention_then_subtracts_emissions() -> None:
    result = calculate_net_removal(
        captured_co2_tonnes=100,
        process_emissions_tco2e=4,
        electricity_mwh=20,
        grid_factor_tco2e_per_mwh=0.5,
        retention_fraction=0.9,
    )

    assert result.retained_capture_tco2 == pytest.approx(90)
    assert result.grid_emissions_tco2e == pytest.approx(10)
    assert result.net_removal_tco2e == pytest.approx(76)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("captured_co2_tonnes", -1),
        ("grid_factor_tco2e_per_mwh", float("inf")),
        ("retention_fraction", 1.01),
    ],
)
def test_accounting_rejects_invalid_scenario_inputs(field: str, value: float) -> None:
    inputs = {
        "captured_co2_tonnes": 100,
        "process_emissions_tco2e": 4,
        "electricity_mwh": 20,
        "grid_factor_tco2e_per_mwh": 0.5,
        "retention_fraction": 0.9,
    }
    inputs[field] = value

    with pytest.raises(ValueError):
        calculate_net_removal(**inputs)


def test_forecast_validation_is_chronological_and_compares_baseline() -> None:
    result = evaluate_capture_forecast(generate_demo_data(days=180))

    assert len(result.predictions) > 7
    assert result.train_end < result.test_start
    assert result.test_start == result.predictions["date"].min()
    assert result.test_end == result.predictions["date"].max()
    assert np.isfinite(
        [
            result.model_mae,
            result.model_rmse,
            result.baseline_mae,
            result.baseline_rmse,
        ]
    ).all()
    assert result.model_mae >= 0
    assert result.baseline_mae >= 0
