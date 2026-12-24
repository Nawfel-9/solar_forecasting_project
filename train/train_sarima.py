"""Trains the two demand models on their complete history. Takes a few minutes.

    python train/train_sarima.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import sarima_model
from utils.config_loader import FIGURES
from utils.preprocessing import load_weekly


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name in ("consumed", "cost"):
        print(f"Training: {name}")
        fitted = sarima_model.fit(name, load_weekly(name))
        joblib.dump(fitted, sarima_model.model_file(name))
        print(f"Saved {sarima_model.model_file(name)}")

        # What the model did not explain should look like noise, without a pattern.
        figure, (errors, correlation) = plt.subplots(2, 1, figsize=(10, 8), layout="tight")
        fitted.resid.plot(ax=errors, title=f"Errors of the model, {name}")
        plot_acf(fitted.resid, lags=40, ax=correlation, title="Correlation of the errors with the previous weeks")
        figure.savefig(FIGURES / f"sarima_energy_{name}_insample_residuals_acf.png")


if __name__ == "__main__":
    main()
