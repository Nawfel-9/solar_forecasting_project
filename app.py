"""Solar forecast and savings.

    streamlit run app.py
"""
import streamlit as st

from models import sarima_model
from models.solar import SolarModel
from utils.config_loader import CONFIG
from utils.evaluation import calculate_financial_summary, scale_to
from utils.preprocessing import align_forecast_data, load_generation, load_weekly, weekly_steps_to_cover
from utils.visualisation import forecast_chart, history_chart

DEFAULTS = CONFIG["app_settings"]
HORIZONS = CONFIG["forecast_horizons"]  # name -> days

st.set_page_config(page_title="Solar Forecasting & Savings", layout="wide")


@st.cache_resource(show_spinner="Loading the models...")
def load_models():
    return SolarModel(), {name: sarima_model.load(name) for name in ("consumed", "cost")}


@st.cache_data
def load_history():
    return load_generation(), {name: load_weekly(name) for name in ("consumed", "cost")}


@st.cache_data(show_spinner="Forecasting...")
def run_forecast(days: int):
    """The power of the reference plant in kW, and the weekly demand. They do not depend on the user's plant."""
    solar, demand_models = load_models()
    generation, demand = load_history()
    power = solar.forecast(generation, days * 24) / 1000
    weekly = {
        name: sarima_model.forecast(model, weekly_steps_to_cover(demand[name].index[-1], power.index[-1]))
        for name, model in demand_models.items()
    }
    return power, weekly


st.title("🌞 Solar Panel Forecast & Savings Estimator")

with st.sidebar:
    st.header("Your solar plant")
    panels = st.number_input("Number of panels", min_value=1, value=DEFAULTS["default_num_panels"])
    panel_kw = st.number_input("Capacity per panel (kW)", min_value=0.01, value=DEFAULTS["default_panel_capacity_kw"],
                               step=0.01, format="%.3f")
    efficiency = st.slider("System efficiency (%)", 50, 100, round(DEFAULTS["default_panel_efficiency"] * 100)) / 100
    tariff = st.number_input("Price of exported energy ($/kWh)", min_value=0.0, value=DEFAULTS["default_export_tariff"],
                             step=0.005, format="%.3f")
    capacity_kw = panels * panel_kw
    st.markdown(f"Total capacity: **{capacity_kw:,.2f} kWp**")
    horizon = st.selectbox("Forecast horizon", list(HORIZONS))

try:
    power, weekly = run_forecast(HORIZONS[horizon])
except FileNotFoundError as error:
    st.error(f"Missing file: {error.filename}. Train the demand models first: python train/train_sarima.py")
    st.stop()

rows = align_forecast_data(power, weekly["consumed"]["mean"], weekly["cost"]["mean"])
summary = calculate_financial_summary(rows, capacity_kw, efficiency, tariff)

forecast_tab, history_tab = st.tabs(["Forecast", "Historical data"])
generation, demand = load_history()
to_user_kw = scale_to(capacity_kw) * efficiency
user_history = generation.iloc[:, 0] / 1000 * to_user_kw

with forecast_tab:
    st.caption(f"{rows.index[0]:%B %d, %Y} to {rows.index[-1]:%B %d, %Y}")
    for column, (label, value) in zip(st.columns(4), {
        "Net savings ($)": f"{summary['savings']:,.0f}",
        "Generated (MWh)": f"{summary['generated_kwh'] / 1000:,.0f}",
        "Consumed (MWh)": f"{summary['consumed_kwh'] / 1000:,.0f}",
        "Price ($/kWh)": f"{summary['average_price']:.3f}",
    }.items()):
        column.metric(label, value)

    shown_days = HORIZONS[horizon]  # as much history as forecast, so that both are readable
    st.plotly_chart(forecast_chart(
        {"power": user_history.iloc[-shown_days * 24:], **{name: series.iloc[-104:] for name, series in demand.items()}},
        {"power": (power * to_user_kw).to_frame("mean"), **weekly},
    ))

    with st.expander("Details of the savings"):
        st.table({
            "Without solar": f"${summary['cost_without_solar']:,.2f}",
            "With solar": f"${summary['cost_with_solar']:,.2f}",
            "Sold to the grid (included above)": f"${summary['export_revenue']:,.2f}",
            "Energy used on site": f"{summary['self_consumed_kwh']:,.0f} kWh",
            "Energy sold": f"{summary['exported_kwh']:,.0f} kWh",
        })
        st.download_button("Download the hourly forecast", rows.assign(your_plant_kw=power * to_user_kw).to_csv(),
                           "forecast.csv", "text/csv")

with history_tab:
    st.caption("Daily average of the simulated power of your plant, and weekly demand.")
    st.plotly_chart(history_chart({"power": user_history.resample("D").mean(), **demand}))
