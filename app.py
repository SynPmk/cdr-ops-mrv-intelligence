from __future__ import annotations

import streamlit as st

from cdr_mrv.accounting import calculate_net_removal
from cdr_mrv.forecasting import evaluate_capture_forecast
from cdr_mrv.quality import flag_capture_outliers, validate_operations_data
from cdr_mrv.synthetic import generate_demo_data


st.set_page_config(
    page_title="CDR Operations & MRV Demo",
    page_icon="🌱",
    layout="wide",
)
st.title("CDR Operations & MRV Intelligence")
st.caption("A process-agnostic portfolio demo using generated data only.")
st.warning(
    "SIMULATION ONLY — every row is synthetic. These outputs are not empirical "
    "measurements, certified MRV, or a verified carbon-removal claim."
)

data = generate_demo_data()
validation_issues = validate_operations_data(data)
if validation_issues:
    st.error("Generated demo data did not pass validation.")
    for issue in validation_issues:
        st.write(f"- {issue}")
    st.stop()

with st.sidebar:
    st.header("Scenario settings")
    period_days = st.slider(
        "Accounting period (days)", min_value=30, max_value=730, value=365
    )
    grid_factor = st.slider(
        "Grid emissions factor (tCO₂e / MWh)",
        min_value=0.0,
        max_value=1.5,
        value=0.4,
        step=0.01,
        help="Illustrative scenario input only; not a location-specific factor.",
    )
    retention_fraction = st.slider(
        "Retained capture assumption",
        min_value=0.0,
        max_value=1.0,
        value=0.9,
        step=0.01,
        help="Scenario multiplier, not a measured or pathway-specific permanence model.",
    )

period_data = data.tail(period_days)
accounting = calculate_net_removal(
    captured_co2_tonnes=float(period_data["captured_co2_tonnes"].sum()),
    process_emissions_tco2e=float(period_data["process_emissions_tco2e"].sum()),
    electricity_mwh=float(period_data["electricity_mwh"].sum()),
    grid_factor_tco2e_per_mwh=grid_factor,
    retention_fraction=retention_fraction,
)

left, middle, right = st.columns(3)
left.metric(
    "Synthetic gross capture",
    f"{accounting.gross_capture_tco2:,.0f} tCO₂",
    help="Generated demo observations for the selected period.",
)
middle.metric(
    "Scenario net removal",
    f"{accounting.net_removal_tco2e:,.0f} tCO₂e",
    help="Retained capture less modeled direct process and electricity emissions.",
)
right.metric(
    "Potential capture outliers",
    f"{int(flag_capture_outliers(data['captured_co2_tonnes']).sum())}",
    help="Robust statistical flags only; not confirmed process faults.",
)

st.subheader("Daily capture and operating context")
chart_data = data.set_index("date")[
    ["captured_co2_tonnes", "electricity_mwh", "uptime_fraction"]
]
st.line_chart(chart_data, height=300)

st.subheader("One-day-ahead forecast evaluation")
evaluation = evaluate_capture_forecast(data)
model_col, baseline_col, period_col = st.columns(3)
model_col.metric("Random forest MAE", f"{evaluation.model_mae:.2f} tCO₂ / day")
baseline_col.metric("Lag-7 baseline MAE", f"{evaluation.baseline_mae:.2f} tCO₂ / day")
period_col.metric(
    "Chronological test window",
    f"{evaluation.test_start:%Y-%m-%d} – {evaluation.test_end:%Y-%m-%d}",
)
st.caption(
    f"Model trained through {evaluation.train_end:%Y-%m-%d}; holdout follows in time. "
    "At each test date, lag features use only preceding observed values. "
    "This evaluates a synthetic series, not real process performance."
)
forecast_chart = evaluation.predictions.set_index("date")[
    ["actual", "random_forest", "lag_7_baseline"]
]
st.line_chart(forecast_chart, height=300)

with st.expander("Accounting formula and boundaries", expanded=True):
    st.code(
        "Scenario net removal (tCO₂e) = "
        "gross captured CO₂ (t) × retained-capture assumption "
        "− direct process emissions (tCO₂e) "
        "− electricity (MWh) × grid factor (tCO₂e/MWh)"
    )
    st.write(
        f"Selected-period inputs: {accounting.gross_capture_tco2:,.2f} tCO₂ "
        f"gross capture; {accounting.retained_capture_tco2:,.2f} tCO₂ after "
        f"the {accounting.retention_fraction:.0%} scenario assumption; "
        f"{accounting.process_emissions_tco2e:,.2f} tCO₂e direct process "
        f"emissions; {accounting.electricity_mwh:,.2f} MWh electricity; "
        f"{accounting.grid_factor_tco2e_per_mwh:.2f} tCO₂e/MWh grid factor; "
        f"{accounting.grid_emissions_tco2e:,.2f} tCO₂e modeled electricity "
        f"emissions. Result: {accounting.net_removal_tco2e:,.2f} tCO₂e."
    )
    st.markdown(
        "**Included in this scenario:** synthetic captured CO₂, synthetic direct "
        "process emissions, and electricity emissions from the adjustable grid "
        "factor. **Not included:** upstream materials, construction and capital "
        "equipment, transport, storage leakage, non-CO₂ effects, coproduct "
        "allocation, or a pathway-specific permanence model. The retained-capture "
        "slider is an assumption, not evidence of durability."
    )

st.subheader("Data checks")
outlier_flags = flag_capture_outliers(data["captured_co2_tonnes"])
st.success(
    f"Required fields and basic bounds passed for {len(data):,} generated daily rows."
)
st.caption(
    f"{int(outlier_flags.sum())} potential capture outlier(s) flagged with a "
    "median-absolute-deviation heuristic. Review them as leads only."
)
with st.expander("Inspect generated rows"):
    st.dataframe(
        data.assign(potential_capture_outlier=outlier_flags).tail(30),
        hide_index=True,
    )
    st.download_button(
        "Download synthetic CSV",
        data.to_csv(index=False).encode("utf-8"),
        file_name="synthetic_cdr_operations_demo.csv",
        mime="text/csv",
    )

st.caption(
    "Generated locally in memory with a fixed seed. No external data source, "
    "company system, or user account is queried by this application."
)
