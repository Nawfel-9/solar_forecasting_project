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

from models import sarima_model
from models.solar import CHUNK, INPUT, SolarModel
from utils.config_loader import CONFIG
from utils.evaluation import calculate_financial_summary
from utils.preprocessing import align_forecast_data, load_generation, load_weekly, weekly_steps_to_cover

HELD_OUT = 52
YEAR = 8760


class Solar(SolarModel):
    """The committed solar model with its data."""

    def __init__(self):
        super().__init__()
        self.frame = load_generation()
        self.watts = self.frame.iloc[:, 0].to_numpy()
        self.scaled = self.inputs(self.frame)

    def from_history(self, starts):
        """The next 12 hours after each start, using true history."""
        batches = np.array_split(starts, max(1, len(starts) // 64))
        out = [self.predict(torch.stack([self.scaled[i - INPUT : i] for i in b])).cpu().numpy() for b in batches]
        return np.concatenate(out)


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
    windows = torch.stack([solar.scaled[i - INPUT : i] for i in starts])
    calendar = torch.stack([solar.scaled[i : i + YEAR, 1:] for i in starts])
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
        described, _ = solar.network.lstm(torch.stack([solar.scaled[i - INPUT : i] for i in sample]))
        weights = solar.network.attention(described).cpu().numpy()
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


def fit_demand(job):
    """Fit one SARIMA model in its own process. job: (series name, weeks held out, weeks to forecast)."""
    name, held_out, steps = job
    series = load_weekly(name)
    return sarima_model.forecast(sarima_model.fit(name, series[:-held_out] if held_out else series), steps)


def evaluate_demand(forecasts):
    print("\nDemand, last 52 weeks held out (mean absolute error, %)")
    table, figures = {}, {}
    for name in ("consumed", "cost"):
        series = load_weekly(name)
        mean, low, high = (forecasts[name][column].to_numpy() for column in ("mean", "low", "high"))
        truth = series[-HELD_OUT:].to_numpy()
        error = lambda p: (np.abs(truth - p) / truth).mean() * 100
        table[name] = {
            "SARIMA": error(mean),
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
    power_kw = solar.forecast(solar.frame, YEAR) / 1e3
    last_week = load_weekly("cost").index[-1]
    app = CONFIG["app_settings"]

    def simulate(hours, panels):
        power = power_kw[:hours]
        weeks = weekly_steps_to_cover(last_week, power.index[-1])
        rows = align_forecast_data(power, consumed[:weeks], cost[:weeks])
        return rows, calculate_financial_summary(
            rows, panels * app["default_panel_capacity_kw"], app["default_panel_efficiency"], app["default_export_tariff"]
        )

    print("\nSavings with the default plant")
    for label, hours in (("1 month", 720), ("1 year", YEAR)):
        s = simulate(hours, app["default_num_panels"])[1]
        print(
            f"{label:8} {s['generated_kwh'] / 1e6:6.2f} GWh   "
            f"saves ${s['savings'] / 1e6:.2f}M of ${s['cost_without_solar'] / 1e6:.1f}M"
        )

    sweep = []
    for panels in (10_000, 50_000, 100_000, 200_000, 300_000, 400_000, 600_000, 800_000):
        s = simulate(YEAR, panels)[1]
        values = {
            "panels": panels,
            "mwp": panels * app["default_panel_capacity_kw"] / 1e3,
            "self": s["self_consumed_kwh"] / 1e6,
            "exp": s["exported_kwh"] / 1e6,
            "save": s["savings"] / 1e6,
        }
        sweep.append({k: round(float(v), 2) for k, v in values.items()})
    print("\nSavings by plant size (GWh and million $ per year)")
    print(pd.DataFrame(sweep).to_string(index=False))

    rows = simulate(YEAR, app["default_num_panels"])[0]
    listed = lambda column, scale, digits: (column.astype(float) / scale).round(digits).tolist()
    first = lambda date: int(rows.index.searchsorted(pd.Timestamp(date)))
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
    results.update(evaluate_savings(solar, full_cost["mean"], full_consumed["mean"]))
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    print(f"\nWrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
