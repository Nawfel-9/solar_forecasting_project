"""Trains the solar model with the settings of config.yaml, or searches for better settings.

    python train/train_lstm.py
"""
import copy
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.lstm_model import LSTMAttention
from models.solar import CHUNK, DEVICE, INPUT, MODEL_FILE, SCALER_FILE
from utils.config_loader import CONFIG, FIGURES
from utils.preprocessing import load_generation, split_end


class Windows:
    """Every (INPUT hours, next CHUNK hours) pair of a period, kept on the graphics card."""

    def __init__(self, period, scaler):
        values = period.to_numpy(dtype="float32").copy()
        values[:, 0] = scaler.transform(period.iloc[:, [0]].to_numpy())[:, 0]
        self.values = torch.tensor(values, device=DEVICE)
        self.count = len(values) - INPUT - CHUNK + 1

    def batches(self, size, shuffle):
        order = torch.randperm(self.count) if shuffle else torch.arange(self.count)
        hours = torch.arange(INPUT + CHUNK, device=DEVICE)
        for starts in order.to(DEVICE).split(size):
            pairs = self.values[starts[:, None] + hours]
            yield pairs[:, :INPUT], pairs[:, INPUT:, 0]


def load_periods():
    """Windows of the training and validation periods. The scaling only knows the first one."""
    settings = CONFIG["preprocessing"]
    before_test, _ = split_end(load_generation(), settings["test_size"])
    train, validation = split_end(before_test, settings["validation_size_from_train"])
    scaler = StandardScaler().fit(train.iloc[:, [0]].to_numpy())
    return Windows(train, scaler), Windows(validation, scaler), scaler


def train(network_params, training_params, periods, epochs):
    """Returns the lowest validation error, the weights that gave it, and the errors of each epoch."""
    train_windows, validation_windows = periods
    model = LSTMAttention(**network_params).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training_params["learning_rate"], weight_decay=training_params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, min_lr=1e-7)
    error = nn.MSELoss()

    history, best, best_weights, best_epoch = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for inputs, answers in train_windows.batches(training_params["batch_size"], shuffle=True):
            optimizer.zero_grad()
            loss = error(model(inputs), answers)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * len(inputs)
        train_error = float(total) / train_windows.count

        model.eval()
        with torch.no_grad():
            validation_error = float(sum(
                error(model(inputs), answers) * len(inputs)
                for inputs, answers in validation_windows.batches(1024, shuffle=False)
            )) / validation_windows.count
        scheduler.step(validation_error)
        history.append((train_error, validation_error))
        print(f"Epoch {epoch:3d}  training {train_error:.5f}  validation {validation_error:.5f}")

        if validation_error < best:
            best, best_weights, best_epoch = validation_error, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= CONFIG["training_params"]["early_stopping_patience"]:
            print("No more progress.")
            break
    return best, best_weights, history


def search():
    """Tries other settings. Copy the best ones to config.yaml, then train."""
    import optuna

    *periods, _ = load_periods()

    def trial_error(trial):
        network = {
            **CONFIG["lstm_params"],
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128, 256]),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        }
        training = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        }
        return train(network, training, periods, CONFIG["training_params"]["epochs"])[0]

    study = optuna.create_study(direction="minimize")
    study.optimize(trial_error, n_trials=CONFIG["training_params"]["optuna_n_trials"])
    print(f"Best validation error: {study.best_value:.5f}, with {study.best_params}")


def main():
    torch.manual_seed(42)
    if CONFIG["training_params"]["run_optuna_search"]:
        return search()

    *periods, scaler = load_periods()
    best, weights, history = train(CONFIG["lstm_params"], CONFIG["training_params"], periods, CONFIG["training_params"]["epochs"])
    # Saved together at the end: a model only works with its own scaler.
    joblib.dump(scaler, SCALER_FILE)
    torch.save({"model_state_dict": weights, "lstm_params_used": CONFIG["lstm_params"], "best_val_loss": best}, MODEL_FILE)
    print(f"Saved {MODEL_FILE} (validation error {best:.5f})")

    figure, axes = plt.subplots(figsize=(10, 6))
    axes.plot(history, label=["Training", "Validation"])
    axes.set(title="Training of the solar model", xlabel="Epoch", ylabel="Mean squared error, scaled")
    axes.legend()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "lstm_training_history_final_model.png")


if __name__ == "__main__":
    main()
