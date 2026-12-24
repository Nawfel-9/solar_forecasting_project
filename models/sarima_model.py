"""The model of the weekly demand, for the consumption and for its cost."""
import joblib
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from utils.config_loader import ARTIFACTS, CONFIG


def model_file(name: str):
    return ARTIFACTS / f"sarima_{name}_model.pkl"


def fit(name: str, series: pd.Series):
    """name: "consumed" or "cost", for the settings of config.yaml."""
    params = CONFIG["sarima_params"][name]
    return SARIMAX(
        series,
        order=tuple(params["order"]),
        seasonal_order=tuple(params["seasonal_order"]),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)


def load(name: str):
    return joblib.load(model_file(name))


def forecast(fitted, weeks: int) -> pd.DataFrame:
    """The weeks after the end of the series, with the limits of the 95% interval."""
    result = fitted.get_forecast(weeks)
    interval = result.conf_int()
    return pd.DataFrame({"mean": result.predicted_mean, "low": interval.iloc[:, 0], "high": interval.iloc[:, 1]})
