"""Reads the prepared data, and brings the hourly and weekly forecasts to the same time axis."""
import numpy as np
import pandas as pd

from utils.config_loader import PREPARED

WEEK = pd.Timedelta(days=7)


def load_generation() -> pd.DataFrame:
    """Hourly power in watts, then the calendar values of each hour."""
    return pd.read_csv(PREPARED / "energy_generated.csv", index_col=0, parse_dates=True)


def load_weekly(name: str) -> pd.Series:
    """Weekly totals. name: "consumed" (kWh) or "cost" ($)."""
    return pd.read_csv(PREPARED / f"energy_{name}.csv", index_col=0, parse_dates=True).iloc[:, 0].asfreq("7D")


def split_end(data, share: float):
    """Separates the last part of a series, without mixing the dates."""
    split = len(data) - int(len(data) * share)
    return data.iloc[:split], data.iloc[split:]


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds the hour and the day of the year as points on a circle.

    23:00 and 00:00 are then close to each other, like December 31 and January 1.
    """
    hour = 2 * np.pi * df.index.hour / 24
    day = 2 * np.pi * df.index.dayofyear / 365.25
    return df.assign(
        hour_sin=np.sin(hour), hour_cos=np.cos(hour), day_of_year_sin=np.sin(day), day_of_year_cos=np.cos(day)
    )


def weekly_steps_to_cover(last_weekly_date: pd.Timestamp, horizon_end: pd.Timestamp) -> int:
    """
    Number of weeks to forecast after last_weekly_date to reach horizon_end.

    The history of the demand ends months before the history of the plant. Its forecast
    starts at its own end, so it has to run through that gap first. Each weekly value
    covers the seven days that start at its date.
    """
    return max(int((horizon_end - last_weekly_date) // WEEK), 1)


def align_forecast_data(power_kw: pd.Series, weekly_consumption: pd.Series, weekly_cost: pd.Series) -> pd.DataFrame:
    """One row per hour of the solar forecast: generation_kw, consumption_kwh and cost_per_kwh."""
    demand = pd.DataFrame({
        "consumption_kwh": weekly_consumption / (7 * 24),
        "cost_per_kwh": weekly_cost / weekly_consumption,
    }).reindex(power_kw.index, method="ffill", tolerance=WEEK - pd.Timedelta(seconds=1))
    if demand.isna().any().any():
        raise ValueError("The demand forecast does not cover the whole solar forecast.")
    return demand.assign(generation_kw=power_kw)
