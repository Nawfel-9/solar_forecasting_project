"""Measure the models and write the values used by the documentation figures.

Run from the project root:

    python docs/evaluation/evaluate.py

Prints the tables of chapter 5 and writes docs/src/data/results.json.
The solar model is evaluated as committed. The SARIMA models are fitted here,
once without the last 52 weeks (accuracy) and once on all weeks (savings).
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib

from models.lstm_model import LSTMAttention
from models.sarima_model import SARIMAModel
from utils.config_loader import load_config
from utils.evaluation import calculate_financial_summary
from utils.preprocessing import add_cyclical_time_features, align_forecast_data, weekly_steps_to_cover

CONFIG = load_config()
DATA = ROOT / CONFIG["data_paths"]["preprocessed_dir"]
ARTIFACTS = ROOT / CONFIG["data_paths"]["models_dir"]
INPUT = CONFIG["preprocessing"]["lstm_time_steps"]
CHUNK = CONFIG["lstm_params"]["output_chunk_size"]
HELD_OUT = 52
YEAR = 8760
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- solar


class Solar:
    """The committed solar model with its data and scaler."""

    def __init__(self):
        p = CONFIG["lstm_params"]
        self.frame = pd.read_csv(DATA / "energy_generated.csv", index_col=0, parse_dates=True)
        self.watts = self.frame.iloc[:, 0].to_numpy()
        scaler = joblib.load(ARTIFACTS / CONFIG["data_paths"]["lstm_scaler_name"])
        self.mean, self.std = scaler.mean_[0], scaler.scale_[0]
        self.model = LSTMAttention(
            p["input_size"], p["hidden_size"], p["num_layers"], p["dropout"], p["bidirectional"], CHUNK
        )
        checkpoint = torch.load(
            ARTIFACTS / CONFIG["data_paths"]["lstm_model_name"], map_location=DEVICE, weights_only=False
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(DEVICE).eval()
        scaled = self.frame.to_numpy(dtype="float32").copy()
        scaled[:, 0] = (self.watts - self.mean) / self.std
        self.inputs = torch.tensor(scaled, device=DEVICE)

    @torch.no_grad()
    def predict(self, windows):
        """Predicted watts, never negative, for a batch of input windows."""
        return torch.clamp(self.model(windows) * self.std + self.mean, min=0)

    def from_history(self, starts):
        """The next 12 hours after each start, using true history."""
        batches = np.array_split(starts, max(1, len(starts) // 64))
        out = [self.predict(torch.stack([self.inputs[i - INPUT : i] for i in b])).cpu().numpy() for b in batches]
        return np.concatenate(out)

    def roll(self, windows, calendar, hours):
        """Forecast many hours by feeding predictions back. calendar: batch x hours x 4."""
        chunks = []
        for k in range(0, hours, CHUNK):
            watts = self.predict(windows)
            chunks.append(watts.cpu().numpy())
            new = torch.cat([((watts - self.mean) / self.std)[:, :, None], calendar[:, k : k + CHUNK]], dim=2)
            windows = torch.cat([windows[:, CHUNK:], new], dim=1)
        return np.concatenate(chunks, axis=1)[:, :hours]


def scores(true, predicted):
    error = true - predicted
    return {
        "MAE kW": np.abs(error).mean() / 1e3,
        "RMSE kW": np.sqrt((error**2).mean()) / 1e3,
        "R2": 1 - (error**2).sum() / ((true - true.mean()) ** 2).sum(),
    }


def calendar_average(frame, watts, n_train):
    """Mean training power at the same hour, within 7 days of the same date."""
    day, hour = frame.index.dayofyear.to_numpy(), frame.index.hour.to_numpy()
    total, count = np.zeros((367, 24)), np.zeros((367, 24))
    np.add.at(total, (day[:n_train], hour[:n_train]), watts[:n_train])
    np.add.at(count, (day[:n_train], hour[:n_train]), 1)
    average = np.zeros((367, 24))
    for d in range(1, 367):
        near = [(d - 1 + shift) % 366 + 1 for shift in range(-7, 8)]
        average[d] = total[near].sum(axis=0) / count[near].sum(axis=0)
    return average[day, hour]


def evaluate_solar(solar):
    frame, watts = solar.frame, solar.watts
    n = len(watts)
    test = int(n * (1 - CONFIG["preprocessing"]["test_size"]))
    average = calendar_average(frame, watts, test)
    blocks = lambda values, starts, size: np.stack([values[i : i + size] for i in starts])

    print("\nSolar, 12 hours ahead")
    starts = np.arange(test, n - CHUNK, CHUNK)
    truth = blocks(watts, starts, CHUNK)
    table = {
        "Calendar average": scores(truth, blocks(average, starts, CHUNK)),
        "LSTM": scores(truth, solar.from_history(starts)),
        "Same hour yesterday": scores(truth, blocks(watts, starts - 24, CHUNK)),
    }
    print(pd.DataFrame(table).T.round(3))

    print("\nSolar, running on its own output from 48 dates")
    starts = np.linspace(test, n - YEAR - 1, 48).astype(int)
    windows = torch.stack([solar.inputs[i - INPUT : i] for i in starts])
    calendar = torch.stack([solar.inputs[i : i + YEAR, 1:] for i in starts])
    truth, predicted = blocks(watts, starts, YEAR), solar.roll(windows, calendar, YEAR)
    typical = blocks(average, starts, YEAR)
    rows = {}
    for days in (1, 30, 180, 365):
        t, p, a = (x[:, : days * 24] for x in (truth, predicted, typical))
        ratio = p.sum(axis=1) / t.sum(axis=1) - 1
        rows[f"{days} days"] = {
            "LSTM MAE": scores(t, p)["MAE kW"],
            "calendar MAE": scores(t, a)["MAE kW"],
            "energy error %": np.abs(ratio).mean() * 100,
            "energy bias %": (p.sum() / t.sum() - 1) * 100,
        }
    print(pd.DataFrame(rows).T.round(1))

    def week(date):
        first = frame.index.searchsorted(pd.Timestamp(date))
        pred = solar.from_history(np.arange(first, first + 168, CHUNK)).ravel()
        return {
            "start": str(frame.index[first]),
            "actual": (watts[first : first + 168] / 1e6).round(3).tolist(),
            "pred": (pred / 1e6).round(3).astype(float).round(3).tolist(),
        }

    sample = np.linspace(test, n - CHUNK - 1, 1000).astype(int)
    with torch.no_grad():
        described, _ = solar.model.lstm(torch.stack([solar.inputs[i - INPUT : i] for i in sample]))
        weights = solar.model.attention(described).cpu().numpy()
    print(f"\nAttention on the first four hours: {weights[:, :4].sum(axis=1).mean():.1%}")

    june = frame.index.searchsorted(pd.Timestamp("2022-06-21"))
    daily = lambda x: (x.reshape(-1, 24).sum(axis=1) / 1e6).astype(float).round(2).tolist()
    return {
        "weeks": {"summer": week("2022-06-20"), "winter": week("2022-12-12")},
        "attention": weights.mean(axis=0).astype(float).round(5).tolist(),
        "window": (watts[june - INPUT : june] / 1e6).round(3).tolist(),
        "hourly": (frame.iloc[:, 0].groupby(frame.index.hour).mean() / 1e6).round(3).tolist(),
        "year": {"start": str(frame.index[starts[0]]), "actual": daily(truth[0]), "pred": daily(predicted[0])},
    }


# --------------------------------------------------------------------------- demand


def load_weekly(name):
    return pd.read_csv(DATA / f"energy_{name}.csv", index_col=0, parse_dates=True).iloc[:, 0].asfreq("7D")


def fit_demand(job):
    """Fit one SARIMA model in its own process. job: (series name, weeks held out, weeks to forecast)."""
    name, held_out, steps = job
    series = load_weekly(name)
    params = CONFIG["sarima_params"][name]
    model = SARIMAModel(tuple(params["order"]), tuple(params["seasonal_order"]))
    model.train(series[:-held_out] if held_out else series)
    return model.forecast(steps)


def evaluate_demand(forecasts):
    print("\nDemand, last 52 weeks held out (mean absolute error, %)")
    table, figures = {}, {}
    for name in ("consumed", "cost"):
        series = load_weekly(name)
        mean, interval = forecasts[name]
        truth = series[-HELD_OUT:].to_numpy()
        error = lambda p: (np.abs(truth - p) / truth).mean() * 100
        low, high = interval.iloc[:, 0].to_numpy(), interval.iloc[:, 1].to_numpy()
        table[name] = {
            "SARIMA": error(mean.to_numpy()),
            "Repeat last year": error(series[-2 * HELD_OUT : -HELD_OUT].to_numpy()),
            "Average of last year": error(series[-2 * HELD_OUT : -HELD_OUT].mean()),
            "Weeks inside 95% interval": ((truth >= low) & (truth <= high)).mean() * 100,
        }
        columns = {"series": series, "pred": mean, "lo": low, "hi": high}
        figures[name] = {k: (np.asarray(v) / 1e6).round(2).tolist() for k, v in columns.items()}
    print(pd.DataFrame(table).round(1))
    return {"cost": figures["cost"], "consumed": figures["consumed"]}


# --------------------------------------------------------------------------- savings


def evaluate_savings(solar, cost, consumed):
    last = solar.frame.index[-1]
    index = pd.date_range(last + pd.Timedelta(hours=1), periods=YEAR, freq="h")
    calendar = add_cyclical_time_features(pd.DataFrame(index=index)).to_numpy(dtype="float32")
    power_kw = solar.roll(solar.inputs[-INPUT:][None], torch.tensor(calendar, device=DEVICE)[None], YEAR)[0] / 1e3
    last_week = load_weekly("cost").index[-1]
    app, reference = CONFIG["app_settings"], CONFIG["lstm_reference_system"]

    def simulate(hours, panels):
        weeks = weekly_steps_to_cover(last_week, last + pd.Timedelta(hours=hours))
        weekly = lambda s: {"values": s.to_numpy()[:weeks], "dates": s.index[:weeks]}
        generated = {"values": power_kw[:hours], "dates": index[:hours]}
        rows = align_forecast_data(
            {"generated": generated, "cost": weekly(cost), "consumed": weekly(consumed)}, index[:hours]
        )
        if rows.isna().any().any():
            raise ValueError("The demand forecast does not cover the solar forecast.")
        return rows, calculate_financial_summary(
            rows.copy(), panels, app["default_panel_capacity_kw"],
            reference["num_panels"], reference["panel_capacity_w"],
            app["default_panel_efficiency"], app["default_export_tariff"],
        )

    print("\nSavings with the default plant")
    for label, hours in (("1 month", 720), ("1 year", YEAR)):
        s = simulate(hours, app["default_num_panels"])[1]
        print(
            f"{label:8} {s['total_energy_generated_kwh_user_system'] / 1e6:6.2f} GWh   "
            f"saves ${s['net_savings_usd_comprehensive'] / 1e6:.2f}M of ${s['cost_without_solar_usd'] / 1e6:.1f}M"
        )

    sweep = []
    for panels in (10_000, 50_000, 100_000, 200_000, 300_000, 400_000, 600_000, 800_000):
        s = simulate(YEAR, panels)[1]
        values = {
            "panels": panels,
            "mwp": s["total_solar_capacity_kwp_user_system"] / 1e3,
            "self": s["energy_self_consumed_kwh"] / 1e6,
            "exp": s["energy_exported_kwh"] / 1e6,
            "save": s["net_savings_usd_comprehensive"] / 1e6,
        }
        sweep.append({k: round(float(v), 2) for k, v in values.items()})
    print("\nSavings by plant size (GWh and million $ per year)")
    print(pd.DataFrame(sweep).to_string(index=False))

    rows = simulate(YEAR, app["default_num_panels"])[0]
    listed = lambda column, scale, digits: (column.astype(float) / scale).round(digits).tolist()
    first = lambda date: int(rows.timestamp.searchsorted(pd.Timestamp(date)))
    day = rows.iloc[first("2024-06-20 04:00") :][:24]  # midnight in New York
    weeks = rows.iloc[first("2024-06-07") :][: 21 * 24]
    return {
        "day": {"gen_ref_mw": listed(day.generation_kw, 1e3, 3), "cons_mw": listed(day.consumption_kwh, 1e3, 2)},
        "weeks3": {
            "gen": listed(weeks.generation_kw, 1e3, 3),
            "cons": listed(weeks.consumption_kwh, 1e3, 2),
            "price": listed(weeks.cost_per_kwh, 1, 4),
        },
        "sweep": sweep,
    }


def main():
    solar = Solar()
    results = evaluate_solar(solar)
    jobs = [(n, h, s) for h, s in ((HELD_OUT, HELD_OUT), (0, 100)) for n in ("cost", "consumed")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        held_cost, held_consumed, full_cost, full_consumed = pool.map(fit_demand, jobs)
    results["sarima"] = evaluate_demand({"cost": held_cost, "consumed": held_consumed})
    results.update(evaluate_savings(solar, full_cost[0], full_consumed[0]))
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    print(f"\nWrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
