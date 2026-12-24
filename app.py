# app.py — Solar Forecasting & Savings Estimator (Streamlit front-end)
import streamlit as st
import pandas as pd
import numpy as np
import torch
import traceback
from pathlib import Path

from utils.config_loader import load_config
from utils.preprocessing import (
    get_device,
    load_all_models_and_scaler,
    load_energy_data_from_config,
    align_forecast_data,
    get_steps_from_config,
    scale_data,
    inverse_scale,
    add_cyclical_time_features,
    watts_to_kw,
    weekly_steps_to_cover,
)
from utils.evaluation import calculate_financial_summary
from utils.visualisation import plot_forecasts_matplotlib, create_plotly_forecast_chart

# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------
CONFIG = load_config()
st.set_page_config(
    page_title=CONFIG.get("app_config", {}).get("page_title", "Solar Forecasting & Savings"),
    layout=CONFIG.get("app_config", {}).get("layout", "wide"),
    initial_sidebar_state=CONFIG.get("app_config", {}).get("initial_sidebar_state", "expanded"),
)

st.markdown("""
<style>
    .stMetricValue { font-size: 28px !important; }
    .stMetricLabel { font-size: 16px !important; }
    .block-container { padding-top: 1rem; padding-bottom: 1rem; }
    button[data-testid="baseButton-primary"] {
        background-color: #FF8C00; color: white; border: none;
        padding: 10px 24px; border-radius: 5px;
    }
    button[data-testid="baseButton-primary"]:hover {
        background-color: #FFA500; color: white;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def run_app():
    st.title(CONFIG.get("app_config", {}).get("main_title", "🌞 Solar Panel Forecast & Savings Estimator"))

    with st.spinner("Loading predictive models and data utilities..."):
        loaded = load_all_models_and_scaler()

    critical = ["lstm", "lstm_scaler", "sarima_cost", "sarima_consumed"]
    missing = [k for k in critical if loaded.get(k) is None]
    if missing:
        st.error(f"Critical component(s) failed to load: {', '.join(missing)}. Please train models first.")
        st.stop()

    lstm_model = loaded["lstm"]
    lstm_scaler = loaded["lstm_scaler"]
    sarima_cost_model = loaded["sarima_cost"]
    sarima_consumed_model = loaded["sarima_consumed"]
    device = get_device()

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Configuration")
        app_cfg = CONFIG.get("app_settings", {})

        horizon_options = list(CONFIG["forecast_horizons"]["steps_map"].keys())
        default_horizon_key = CONFIG["forecast_horizons"]["default_app_horizon"]
        default_horizon_index = horizon_options.index(default_horizon_key) if default_horizon_key in horizon_options else 0
        selected_horizon_key = st.selectbox("Select Forecast Horizon:", options=horizon_options, index=default_horizon_index)

        st.markdown("---")
        st.subheader("☀️ Solar Panel System (Your Desired Setup)")
        num_panels = st.number_input("Number of Solar Panels:", min_value=1,
                                     value=int(app_cfg.get("default_num_panels", 10)), step=1)
        default_panel_cap_kw = float(app_cfg.get("default_panel_capacity_kw", 0.350))
        panel_capacity_kw = st.number_input("Capacity per Panel (kW):", min_value=0.010,
                                             value=default_panel_cap_kw, step=0.010, format="%.3f")
        panel_efficiency = (
            st.slider("System Efficiency (%):", min_value=50, max_value=100,
                      value=int(app_cfg.get("default_panel_efficiency", 0.85) * 100), step=1)
            / 100.0
        )
        export_tariff = st.number_input("Export Tariff ($/kWh, if any):", min_value=0.00,
                                         value=float(app_cfg.get("default_export_tariff", 0.05)),
                                         step=0.001, format="%.3f")
        st.markdown(f"*Total User-Defined System Capacity: **{num_panels * panel_capacity_kw:.2f} kWp***")

        st.markdown("---")
        st.subheader("📊 Chart & Data")
        plot_engine = st.radio("Chart Engine:", ["Plotly (Interactive)", "Matplotlib (Static)"], index=0)

    # --- Main tabs ---
    tab_dashboard, tab_historical, tab_details = st.tabs(
        ["📈 Forecast Dashboard", "📊 Historical Data", "🛠️ Config Info"]
    )

    # -----------------------------------------------------------------------
    with tab_dashboard:
        st.header("Forecasts & Financial Impact")
        if st.button("🚀 Generate Forecast & Estimate Savings", type="primary", use_container_width=True):

            # Initialise result holders
            financial_summary = None
            historical_for_plot = None
            forecasts_raw_model_output = None
            aligned_forecast_df = None
            user_system_actual_power_kw_series_for_plot = None

            with st.status("Running forecasting pipeline...", expanded=True) as pipeline_status:
                try:
                    # 1. Load historical data
                    pipeline_status.update(label="Loading historical data...")
                    hist_cost, hist_consumed, hist_gen_actual_reference_df = load_energy_data_from_config()
                    if hist_gen_actual_reference_df.empty or hist_cost.empty or hist_consumed.empty:
                        st.error("Failed to load historical data.")
                        st.stop()

                    target_col = CONFIG["data_paths"]["lstm_target_column_name"]
                    hist_gen_actual_reference = hist_gen_actual_reference_df[target_col]

                    # 2. Resolve forecast step counts
                    forecast_steps = get_steps_from_config(selected_horizon_key, CONFIG)
                    hourly_steps = forecast_steps.get("hourly", 720)

                    # 3. LSTM solar generation forecast (iterative direct multi-step)
                    pipeline_status.update(label="Forecasting solar generation (LSTM)...")
                    lstm_params = CONFIG["lstm_params"]
                    time_steps = CONFIG["preprocessing"]["lstm_time_steps"]
                    output_chunk_size = lstm_params.get("output_chunk_size", 24)

                    all_predictions_unscaled = []
                    if len(hist_gen_actual_reference_df) >= time_steps:
                        last_sequence_df = hist_gen_actual_reference_df.iloc[-time_steps:]
                        current_sequence_scaled_df = last_sequence_df.copy()
                        current_sequence_scaled_df[target_col] = scale_data(last_sequence_df[target_col], lstm_scaler)

                        lstm_model.eval()
                        with torch.no_grad():
                            for _ in range(int(np.ceil(hourly_steps / output_chunk_size))):
                                input_tensor = (
                                    torch.tensor(current_sequence_scaled_df.values, dtype=torch.float32)
                                    .unsqueeze(0)
                                    .to(device)
                                )
                                chunk_scaled = lstm_model(input_tensor).squeeze(0).cpu().numpy()
                                chunk_unscaled = np.maximum(inverse_scale(chunk_scaled, lstm_scaler), 0.0)
                                all_predictions_unscaled.append(chunk_unscaled)

                                last_ts = current_sequence_scaled_df.index[-1]
                                future_dates = pd.date_range(
                                    start=last_ts + pd.Timedelta(hours=1),
                                    periods=output_chunk_size, freq="h",
                                )
                                future_chunk_df = pd.DataFrame(index=future_dates)
                                future_chunk_df = add_cyclical_time_features(future_chunk_df)
                                future_chunk_df[target_col] = scale_data(
                                    pd.Series(chunk_unscaled, index=future_dates), lstm_scaler
                                )
                                future_chunk_df = future_chunk_df[current_sequence_scaled_df.columns]
                                current_sequence_scaled_df = pd.concat(
                                    [current_sequence_scaled_df.iloc[output_chunk_size:], future_chunk_df]
                                )

                        # The LSTM predicts watts; everything downstream works in kW.
                        final_predictions = watts_to_kw(np.concatenate(all_predictions_unscaled)[:hourly_steps])
                        forecast_start = hist_gen_actual_reference.index[-1] + pd.Timedelta(hours=1)
                        forecast_dates = pd.date_range(start=forecast_start, periods=len(final_predictions), freq="h")
                        forecasts_raw_model_output = {
                            "generated": {"values": final_predictions, "dates": forecast_dates}
                        }
                    else:
                        st.warning("Not enough historical data for LSTM forecast.")
                        forecasts_raw_model_output = {"generated": {}}

                    # 4. SARIMA cost & consumption forecasts
                    pipeline_status.update(label="Forecasting cost & consumption (SARIMA)...")
                    # Demand history may end before generation history, so forecast far
                    # enough for both forecasts to cover the same dates.
                    horizon_end = hist_gen_actual_reference.index[-1] + pd.Timedelta(hours=hourly_steps)
                    last_demand_date = min(hist_cost.index[-1], hist_consumed.index[-1])
                    weekly_steps_sarima = weekly_steps_to_cover(last_demand_date, horizon_end)
                    fc_cost_mean, fc_cost_ci = sarima_cost_model.forecast(steps=weekly_steps_sarima)
                    forecasts_raw_model_output["cost"] = {
                        "values": fc_cost_mean.values,
                        "dates": fc_cost_mean.index,
                        "conf_int": fc_cost_ci,
                    }
                    fc_cons_mean, fc_cons_ci = sarima_consumed_model.forecast(steps=weekly_steps_sarima)
                    forecasts_raw_model_output["consumed"] = {
                        "values": fc_cons_mean.values,
                        "dates": fc_cons_mean.index,
                        "conf_int": fc_cons_ci,
                    }

                    # 5. Align to hourly resolution
                    pipeline_status.update(label="Aligning data to hourly resolution...")
                    master_hourly_idx = forecasts_raw_model_output.get("generated", {}).get("dates")
                    if master_hourly_idx is None or master_hourly_idx.empty:
                        master_hourly_idx = pd.date_range(
                            start=hist_gen_actual_reference.index[-1] + pd.Timedelta(hours=1),
                            periods=hourly_steps, freq="h",
                        )
                    aligned_forecast_df = align_forecast_data(forecasts_raw_model_output, master_hourly_idx)
                    if aligned_forecast_df[["cost_per_kwh", "consumption_kwh"]].isna().any().any():
                        raise ValueError("The demand forecast does not cover the whole solar forecast period.")

                    # 6. Financial evaluation
                    pipeline_status.update(label="Calculating financial impact...")
                    ref_sys = CONFIG.get("lstm_reference_system", {})
                    ref_num_panels = ref_sys.get("num_panels", 0)
                    ref_panel_capacity_w = ref_sys.get("panel_capacity_w", 0)

                    if not (ref_num_panels > 0 and ref_panel_capacity_w > 0):
                        st.error("CRITICAL CONFIG ERROR: 'lstm_reference_system' is missing or zero in config.yaml.")
                        financial_summary = {}
                    else:
                        financial_summary = calculate_financial_summary(
                            aligned_forecast_df_hourly=aligned_forecast_df.copy(),
                            user_num_panels=num_panels,
                            user_panel_capacity_kw=panel_capacity_kw,
                            reference_num_panels=ref_num_panels,
                            reference_panel_capacity_w=ref_panel_capacity_w,
                            panel_efficiency=panel_efficiency,
                            export_tariff_rate=export_tariff,
                            import_tariff_col="cost_per_kwh",
                        )

                    # 7. Scale historical and forecast generation to user system size
                    scaled_hist_gen = watts_to_kw(hist_gen_actual_reference)
                    user_system_actual_power_kw_series_for_plot = pd.Series(dtype=float)

                    if ref_num_panels > 0 and ref_panel_capacity_w > 0:
                        ref_total_kwp = float(ref_num_panels) * float(ref_panel_capacity_w) / 1000.0
                        user_total_kwp = float(num_panels) * float(panel_capacity_kw)
                        scaling_factor = user_total_kwp / ref_total_kwp if ref_total_kwp > 0 else 0

                        if not hist_gen_actual_reference.empty:
                            scaled_hist_gen = watts_to_kw(hist_gen_actual_reference) * scaling_factor
                        if "generation_kw" in aligned_forecast_df.columns:
                            user_gen_potential = aligned_forecast_df["generation_kw"] * scaling_factor
                            user_gen_actual_kw = user_gen_potential * panel_efficiency
                            user_system_actual_power_kw_series_for_plot = pd.Series(
                                user_gen_actual_kw.values, index=master_hourly_idx
                            )

                    pipeline_status.update(label="Pipeline completed successfully!", state="complete", expanded=False)

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.error(f"Traceback:\n{traceback.format_exc()}")
                    financial_summary = None
                    pipeline_status.update(label=f"Pipeline Error: {e}", state="error")

            # --- Display results (outside st.status block) ---
            if financial_summary:
                horizon_days = financial_summary.get("total_hours_forecasted", hourly_steps) // 24
                st.subheader("📊 Key Forecast Metrics")
                cols = st.columns(4)
                cols[0].metric(
                    "☀️ Energy Generated (Your System)",
                    f"{financial_summary.get('total_energy_generated_kwh_user_system', 0):.0f} kWh",
                    help=f"Total solar energy your system is forecasted to generate over {horizon_days} days.",
                )
                cols[1].metric(
                    "🏠 Energy Consumed",
                    f"{financial_summary.get('total_energy_consumed_kwh', 0):.0f} kWh",
                    help=f"Total electricity forecasted for consumption over {horizon_days} days.",
                )
                cols[2].metric(
                    "💰 Avg. Import Price",
                    f"${financial_summary.get('average_import_price_forecasted', 0.0):.3f} /kWh",
                    help=f"Average forecasted price of grid electricity over {horizon_days} days.",
                )
                cols[3].metric(
                    "💸 Gross Value of Solar",
                    f"${financial_summary.get('net_savings_usd_simplified', 0.0):.2f}",
                    help="Total Non-Negative Generated kWh × Avg. Import Price.",
                )

                with st.expander("Visual Forecasts", expanded=True):
                    historical_for_plot = {
                        "generated": scaled_hist_gen,
                        "cost": hist_cost,
                        "consumed": hist_consumed,
                    }
                    if plot_engine == "Plotly (Interactive)":
                        plotly_fig = create_plotly_forecast_chart(
                            historical_for_plot,
                            forecasts_raw_model_output,
                            user_system_generation_forecast_kw=user_system_actual_power_kw_series_for_plot,
                            aligned_hourly_overlay=aligned_forecast_df,
                        )
                        st.plotly_chart(plotly_fig, use_container_width=True)
                    else:
                        forecasts_for_mpl = {
                            "cost": forecasts_raw_model_output.get("cost", {}),
                            "consumed": forecasts_raw_model_output.get("consumed", {}),
                        }
                        if not user_system_actual_power_kw_series_for_plot.empty:
                            forecasts_for_mpl["generated"] = {
                                "dates": user_system_actual_power_kw_series_for_plot.index,
                                "values": user_system_actual_power_kw_series_for_plot.values,
                            }
                        else:
                            forecasts_for_mpl["generated"] = forecasts_raw_model_output.get("generated", {})
                        mpl_fig = plot_forecasts_matplotlib(
                            historical_for_plot,
                            forecasts_for_mpl,
                            aligned_hourly_overlay=aligned_forecast_df,
                        )
                        st.pyplot(mpl_fig)

                with st.expander("Detailed Financial Summary & Data Export", expanded=False):
                    st.subheader("Detailed Financial Breakdown")
                    fin_cols = st.columns(2)
                    fin_cols[0].metric("Cost without Solar:", f"${financial_summary.get('cost_without_solar_usd', 0.0):.2f}")
                    fin_cols[0].metric(
                        "Net Cost with Solar (Import − Export Revenue):",
                        f"${financial_summary.get('cost_with_solar_usd', 0.0):.2f}",
                    )
                    fin_cols[1].metric("Comprehensive Net Savings:", f"${financial_summary.get('net_savings_usd_comprehensive', 0.0):.2f}")
                    fin_cols[1].metric("Revenue from Export:", f"${financial_summary.get('revenue_from_export_usd', 0.0):.2f}")
                    st.markdown(
                        f"_Calculations based on a {num_panels}-panel, "
                        f"{panel_capacity_kw * 1000:.0f} W/panel system "
                        f"with {panel_efficiency * 100:.0f}% efficiency._"
                    )

    # -----------------------------------------------------------------------
    with tab_details:
        st.header("🛠️ Configuration Information")
        st.info("Key parameters loaded from `config.yaml` that define model behaviour and app defaults.")

        st.subheader("File & Data Paths")
        dc = CONFIG["data_paths"]
        st.json({
            "Preprocessed Data Directory": dc.get("preprocessed_dir"),
            "Model Artifacts Directory": dc.get("models_dir"),
            "Generation Data File (Hourly)": dc.get("energy_generated_csv"),
            "LSTM Target Column": dc.get("lstm_target_column_name"),
            "Cost Data File (Weekly)": dc.get("energy_cost_csv"),
            "Consumption Data File (Weekly)": dc.get("energy_consumed_csv"),
        })

        st.subheader("LSTM Reference System")
        ref_sys = CONFIG.get("lstm_reference_system", {})
        st.json({
            "Number of Panels": ref_sys.get("num_panels"),
            "Capacity per Panel (Watts)": ref_sys.get("panel_capacity_w"),
        })

        st.subheader("Key LSTM Model & Training Parameters")
        st.json({
            "Input Features": CONFIG["lstm_params"].get("input_size"),
            "Hidden Layer Size": CONFIG["lstm_params"].get("hidden_size"),
            "Number of Layers": CONFIG["lstm_params"].get("num_layers"),
            "Dropout Rate": CONFIG["lstm_params"].get("dropout"),
            "Bidirectional": CONFIG["lstm_params"].get("bidirectional"),
            "Output Chunk Size (hours)": CONFIG["lstm_params"].get("output_chunk_size"),
            "Input Sequence Length (hours)": CONFIG["preprocessing"].get("lstm_time_steps"),
            "Batch Size": CONFIG["training_params"].get("lstm_batch_size"),
            "Initial Learning Rate": CONFIG["training_params"].get("lstm_learning_rate"),
            "Weight Decay": CONFIG["training_params"].get("lstm_weight_decay"),
        })

        st.subheader("Key SARIMA Model Parameters")
        sarima_p = CONFIG.get("sarima_params", {})
        st.markdown("**Cost Model:**")
        st.json(sarima_p.get("cost", {}))
        st.markdown("**Consumption Model:**")
        st.json(sarima_p.get("consumed", {}))


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_app()
