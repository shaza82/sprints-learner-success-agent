"""PyTorch model definitions only (no data loading, no NLP)."""
import torch
from torch import nn


class RiskClassifier(nn.Module):
    """Feed-forward network: structured engagement features -> P(High Risk)."""

    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # logits


class SequencePredictor(nn.Module):
    """LSTM over the 5-week quiz sequence. Predicts the final-project outcome (logit of 'pass').

    The LSTM cell keeps a cell state c_t that is updated additively:
        c_t = f_t * c_{t-1} + i_t * g_t
    The forget gate f_t can drive the contribution of early-week noise towards 0, and because the
    cell state path is additive (not repeatedly squashed) gradients do not vanish across weeks.
    """

    def __init__(self, input_size=2, hidden_size=12):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1]).squeeze(-1)

    @torch.no_grad()
    def forget_gates(self, x):
        """Recompute f_t for every week from the trained weights (for the report)."""
        w_ih, w_hh = self.lstm.weight_ih_l0, self.lstm.weight_hh_l0
        b = self.lstm.bias_ih_l0 + self.lstm.bias_hh_l0
        H = self.hidden_size
        h = torch.zeros(x.size(0), H)
        c = torch.zeros(x.size(0), H)
        gates = []
        for t in range(x.size(1)):
            z = x[:, t] @ w_ih.T + h @ w_hh.T + b
            i, f, g, o = z.chunk(4, dim=1)
            i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
            c = f * c + i * g
            h = o * torch.tanh(c)
            gates.append(f.mean(dim=1))
        return torch.stack(gates, dim=1)  # (n, weeks)


class AutoEncoder(nn.Module):
    """Small autoencoder: features -> 2-D latent space -> reconstruction."""

    def __init__(self, n_features, latent=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_features, 8), nn.Tanh(), nn.Linear(8, latent))
        self.dec = nn.Sequential(nn.Linear(latent, 8), nn.Tanh(), nn.Linear(8, n_features))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z
