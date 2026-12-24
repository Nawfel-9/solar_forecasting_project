"""The trained solar model: from the history of the plant to a forecast in watts."""
import joblib
import numpy as np
import pandas as pd
import torch

from models.lstm_model import LSTMAttention
from utils.config_loader import ARTIFACTS, CONFIG
from utils.preprocessing import add_cyclical_time_features

MODEL_FILE = ARTIFACTS / "lstm_solar_generator.pth"
SCALER_FILE = ARTIFACTS / "lstm_scaler.pkl"
INPUT = CONFIG["preprocessing"]["lstm_time_steps"]
CHUNK = CONFIG["lstm_params"]["output_chunk_size"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SolarModel:
    def __init__(self):
        scaler = joblib.load(SCALER_FILE)
        self.mean, self.std = scaler.mean_[0], scaler.scale_[0]
        self.network = LSTMAttention(**CONFIG["lstm_params"]).to(DEVICE).eval()
        saved = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
        self.network.load_state_dict(saved["model_state_dict"])

    def inputs(self, history: pd.DataFrame) -> torch.Tensor:
        """The rows of energy_generated.csv as the network expects them: power first, scaled."""
        values = history.to_numpy(dtype="float32").copy()
        values[:, 0] = (history.iloc[:, 0].to_numpy() - self.mean) / self.std
        return torch.tensor(values, device=DEVICE)

    @torch.no_grad()
    def predict(self, windows: torch.Tensor) -> torch.Tensor:
        """The CHUNK hours that follow each window, in watts."""
        return torch.clamp(self.network(windows) * self.std + self.mean, min=0)

    def roll(self, windows: torch.Tensor, calendar: torch.Tensor, hours: int) -> np.ndarray:
        """
        Longer forecasts: each prediction becomes the input of the next one.

        windows: batch x INPUT x values. calendar: batch x hours x calendar values of the hours to predict.
        """
        chunks = []
        for start in range(0, hours, CHUNK):
            watts = self.predict(windows)
            chunks.append(watts.cpu().numpy())
            power = ((watts - self.mean) / self.std).unsqueeze(2)
            windows = torch.cat([windows[:, CHUNK:], torch.cat([power, calendar[:, start : start + CHUNK]], dim=2)], dim=1)
        return np.concatenate(chunks, axis=1)[:, :hours]

    def forecast(self, history: pd.DataFrame, hours: int) -> pd.Series:
        """Watts for each hour after the end of the history."""
        whole_chunks = -(-hours // CHUNK) * CHUNK
        index = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=whole_chunks, freq="h")
        calendar = add_cyclical_time_features(pd.DataFrame(index=index)).to_numpy(dtype="float32")
        window = self.inputs(history.iloc[-INPUT:])
        watts = self.roll(window[None], torch.tensor(calendar, device=DEVICE)[None], hours)[0]
        return pd.Series(watts, index[:hours])
