"""The network of the solar forecast."""
import torch
from torch import nn


class Attention(nn.Module):
    """Gives a weight to each hour of the input. The weights add up to 1."""

    def __init__(self, size: int, hidden_size: int):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, described: torch.Tensor) -> torch.Tensor:  # batch x hours x size -> batch x hours
        return torch.softmax(self.attn_net(described).squeeze(2), dim=1)


class LSTMAttention(nn.Module):
    """
    Reads the last hours and predicts the next ones, all at once.

    Input: batch x hours x values, scaled. Output: batch x output_chunk_size, scaled.
    The output can be negative, because 0 W is a negative number once scaled. Negative
    power is removed after converting back to watts.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float,
                 bidirectional: bool, output_chunk_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0)
        described_size = hidden_size * (2 if bidirectional else 1)
        self.attention = Attention(described_size, hidden_size)
        self.fc = nn.Linear(described_size, output_chunk_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        described, _ = self.lstm(x)
        weights = self.attention(described).unsqueeze(1)
        return self.fc(torch.bmm(weights, described).squeeze(1))
