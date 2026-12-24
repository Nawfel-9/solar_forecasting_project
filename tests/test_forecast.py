import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.solar import CHUNK, INPUT, SolarModel
from scripts.build_consumption_data import create_weekly_series
from utils.evaluation import calculate_financial_summary
from utils.preprocessing import align_forecast_data, load_generation, weekly_steps_to_cover


def weekly(start, steps, value):
    return pd.Series(float(value), pd.date_range(start, periods=steps, freq="7D"))


@pytest.mark.parametrize("hours", [720, 4320, 8760])
def test_demand_covers_the_solar_forecast(hours):
    last_demand, last_solar = pd.Timestamp("2023-06-09"), pd.Timestamp("2023-12-31 23:30")
    index = pd.date_range(last_solar + pd.Timedelta(hours=1), periods=hours, freq="h")
    steps = weekly_steps_to_cover(last_demand, index[-1])
    first = last_demand + pd.Timedelta(days=7)
    rows = align_forecast_data(pd.Series(1.0, index), weekly(first, steps, 16800), weekly(first, steps, 1680))
    assert rows["consumption_kwh"].to_numpy() == pytest.approx(100.0)
    assert rows["cost_per_kwh"].to_numpy() == pytest.approx(0.1)


def test_demand_is_not_carried_past_its_last_week():
    past = weekly("2023-06-16", 4, 1.0)
    with pytest.raises(ValueError, match="does not cover"):
        align_forecast_data(pd.Series(1.0, pd.date_range("2024-01-01", periods=24, freq="h")), past, past)


def test_savings_are_calculated_hour_by_hour():
    # A 7.5 MW plant at full power for one hour, then a night: 7,500 kWh and 0.
    rows = pd.DataFrame({"generation_kw": [7500.0, 0.0], "consumption_kwh": 1000.0, "cost_per_kwh": 0.2})
    result = calculate_financial_summary(rows, capacity_kw=7500, efficiency=1.0, export_tariff=0.05)
    assert result["generated_kwh"] == pytest.approx(7500)
    assert [result[key] for key in ("self_consumed_kwh", "exported_kwh", "imported_kwh")] == [1000, 6500, 1000]
    assert result["cost_without_solar"] == pytest.approx(400)
    assert result["savings"] == pytest.approx(200 + 6500 * 0.05)
    half = calculate_financial_summary(rows, capacity_kw=3750, efficiency=1.0, export_tariff=0.05)
    assert half["generated_kwh"] == pytest.approx(3750)


def test_weeks_add_up_to_the_months():
    weeks = create_weekly_series(pd.Series([100.0, 200.0, 300.0]))
    assert weeks.sum() == pytest.approx(600)
    assert 12 <= len(weeks) <= 15 and (weeks > 0).all()


def test_model_predicts_darkness_and_daylight():
    model, history = SolarModel(), load_generation().iloc[-70 * 24:]  # not used in training
    watts, inputs = history.iloc[:, 0].to_numpy(), model.inputs(history)
    starts = range(INPUT, len(history) - CHUNK, CHUNK)
    predicted = np.concatenate([model.predict(inputs[None, i - INPUT : i]).cpu().numpy() for i in starts])
    actual = np.stack([watts[i : i + CHUNK] for i in starts])
    assert predicted[actual == 0].mean() < 0.02 * 7_500_000
    assert predicted.mean() == pytest.approx(actual.mean(), rel=0.25)


def test_long_forecast_continues_the_history():
    history = load_generation()
    forecast = SolarModel().forecast(history, hours=30)
    assert len(forecast) == 30 and forecast.index[0] - history.index[-1] == pd.Timedelta(hours=1)
    assert (forecast >= 0).all() and forecast.max() > 100_000
