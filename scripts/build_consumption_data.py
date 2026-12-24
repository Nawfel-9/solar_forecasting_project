"""Turns the monthly electricity bills of New York City into weekly series.

    python scripts/build_consumption_data.py

Reads raw_data.consumption_csv and writes energy_consumed.csv and energy_cost.csv in data/preprocessed/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config_loader import CONFIG, PREPARED, ROOT

START = "2010-01-01"
VARIATION = 0.15  # weeks differ from each other by about 15%


def create_weekly_series(monthly: pd.Series) -> pd.Series:
    """
    Splits each month into 4 or 5 weeks that add up to its total.

    The weekly differences are drawn at random, always in the same way: the real ones are not published.
    """
    random = np.random.RandomState(42)
    weeks = []
    for total in monthly:
        shares = random.normal(1.0, VARIATION, size=4 + random.choice([0, 1]))
        weeks.extend(total * shares / shares.sum())
    return pd.Series(weeks, pd.date_range(START, periods=len(weeks), freq="7D"))


def main():
    bills = pd.read_csv(ROOT / CONFIG["raw_data"]["consumption_csv"],
                        usecols=["Revenue Month", "Current Charges", "Consumption (KWH)"])
    monthly = bills.groupby(pd.to_datetime(bills["Revenue Month"])).sum(numeric_only=True)
    PREPARED.mkdir(parents=True, exist_ok=True)
    for column, name, title in (("Consumption (KWH)", "consumed", "Consumption (KWH)"), ("Current Charges", "cost", "Cost ($)")):
        weekly = create_weekly_series(monthly[column])
        weekly.to_frame(title).to_csv(PREPARED / f"energy_{name}.csv")
        print(f"energy_{name}.csv: {len(weekly)} weeks")


if __name__ == "__main__":
    main()
