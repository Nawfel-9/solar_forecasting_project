import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.evaluation import calculate_financial_summary
from utils.preprocessing import align_forecast_data, watts_to_kw, weekly_steps_to_cover


def weekly_forecast(start, steps, value):
    return {"dates": pd.date_range(start, periods=steps, freq="7D"), "values": np.full(steps, value)}


@pytest.mark.parametrize("hours", [720, 4320, 8760])
def test_demand_covers_the_solar_forecast(hours):
    last_demand, last_solar = pd.Timestamp("2023-06-09"), pd.Timestamp("2023-12-31 23:30")
    index = pd.date_range(last_solar + pd.Timedelta(hours=1), periods=hours, freq="h")
    steps = weekly_steps_to_cover(last_demand, last_solar + pd.Timedelta(hours=hours))
    first = last_demand + pd.Timedelta(days=7)
    aligned = align_forecast_data({
        "generated": {"dates": index, "values": np.ones(hours)},
        "cost": weekly_forecast(first, steps, 1680.0),
        "consumed": weekly_forecast(first, steps, 16800.0),
    }, index)
    assert aligned["consumption_kwh"].to_numpy() == pytest.approx(100.0)
    assert aligned["cost_per_kwh"].to_numpy() == pytest.approx(0.1)


def test_demand_is_not_carried_past_its_last_week():
    index = pd.date_range("2024-01-01", periods=24, freq="h")
    aligned = align_forecast_data({
        "cost": weekly_forecast("2023-06-16", 4, 1.0),
        "consumed": weekly_forecast("2023-06-16", 4, 1.0),
    }, index)
    assert aligned["consumption_kwh"].isna().all()


def test_energy_is_computed_in_kwh():
    # A 7.5 MW system at full power for 10 hours yields 75,000 kWh.
    frame = pd.DataFrame({
        "generation_kw": watts_to_kw(np.full(10, 7_500_000.0)),
        "cost_per_kwh": 0.2,
        "consumption_kwh": 1000.0,
    })
    result = calculate_financial_summary(frame, 10000, 0.75, 10000, 750, panel_efficiency=1.0)
    assert result["total_energy_generated_kwh_user_system"] == pytest.approx(75_000)
    assert result["net_savings_usd_simplified"] == pytest.approx(15_000)


def test_model_predicts_darkness_and_daylight():
    from models.lstm_model import LSTMAttention
    from utils.preprocessing import CONFIG, load_energy_data_from_config, load_scaler, scale_data

    params = {k: CONFIG["lstm_params"][k] for k in
              ("input_size", "hidden_size", "num_layers", "dropout", "bidirectional", "output_chunk_size")}
    root = Path(__file__).resolve().parents[1]
    model = LSTMAttention(**params)
    saved = torch.load(root / "models/artifacts/lstm_solar_generator.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    _, _, data = load_energy_data_from_config()
    target, scaler = CONFIG["data_paths"]["lstm_target_column_name"], load_scaler("lstm_scaler_name")
    scaled = data.copy()
    scaled[target] = scale_data(data[target], scaler)
    values = scaled.to_numpy(dtype="float32")
    starts = range(len(data) - 60 * 24, len(data) - 12, 12)  # last 60 days, not used in training
    with torch.no_grad():
        output = model(torch.tensor(np.stack([values[i - 168:i] for i in starts]))).numpy()
    predicted = np.maximum(output * scaler.scale_[0] + scaler.mean_[0], 0)
    actual = np.stack([data[target].to_numpy()[i:i + 12] for i in starts])
    assert predicted[actual == 0].mean() < 0.02 * 7_500_000
    assert predicted.mean() == pytest.approx(actual.mean(), rel=0.25)
