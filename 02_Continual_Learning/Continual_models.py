from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector


@dataclass(frozen=True)
class Architecture:
    input_size: int
    hidden_size: int
    recurrent_layers: int
    kan_hidden_size: int
    grid_intervals: int
    spline_degree: int
    grid_min: float
    grid_max: float
    coefficient_scale: float


class KAN(nn.Module):
    """Add a SiLU base branch and a learnable B-spline branch."""

    def __init__(self, inputs, outputs, cfg):
        super().__init__()
        self.degree = cfg.spline_degree
        self.step = (cfg.grid_max - cfg.grid_min) / cfg.grid_intervals
        indices = torch.arange(-self.degree, cfg.grid_intervals + self.degree + 1)
        self.register_buffer("knots", cfg.grid_min + indices * self.step)
        self.base = nn.Linear(inputs, outputs, bias=False)
        basis_count = cfg.grid_intervals + self.degree
        std = cfg.coefficient_scale / inputs ** 0.5
        self.coef = nn.Parameter(torch.randn(outputs, inputs, basis_count) * std)
        self.scale = nn.Parameter(torch.ones(outputs, inputs, 1))

    def forward(self, x):
        u, g = x.unsqueeze(-1), self.knots
        basis = ((u >= g[:-1]) & (u < g[1:])).to(x.dtype)
        for k in range(1, self.degree + 1):
            left = (u - g[:-k-1]) * basis[..., :-1]
            right = (g[k+1:] - u) * basis[..., 1:]
            basis = (left + right) / (self.step * k)
        spline = F.linear(basis.flatten(1), (self.coef * self.scale).flatten(1))
        return self.base(F.silu(x)) + spline


class SharedBiLSTMKAN(nn.Module):
    """A bidirectional encoder and a single SOH head shared across tasks."""

    def __init__(self, cfg):
        super().__init__()
        self.rnn = nn.LSTM(cfg.input_size, cfg.hidden_size, cfg.recurrent_layers,
                           batch_first=True, bidirectional=True)
        # Concatenate both directions and predict one scalar SOH per sequence.
        self.head = nn.Sequential(
            KAN(2 * cfg.hidden_size, cfg.kan_hidden_size, cfg),
            KAN(cfg.kan_hidden_size, 1, cfg),
        )

    def forward(self, x):
        sequence, _ = self.rnn(x)
        return self.head(sequence[:, -1, :]).flatten()

    def update_batch(self, x, y, optimizer):
        """Update shared weights using the objective of the selected method."""
        self.train()
        optimizer.zero_grad(set_to_none=True)
        loss = self.objective(x, y)
        loss.backward()
        optimizer.step()
        return loss.detach()


class Incremental(SharedBiLSTMKAN):
    """Fine-tune the existing encoder and head directly on the incoming task."""

    def objective(self, x, y):
        return F.mse_loss(self(x), y.reshape(-1))

    def finish_task(self, x_train, y_train):
        """Carry forward only the fitted network. No replay or consolidation."""
        return None


class EWC(SharedBiLSTMKAN):
    """Retain a cumulative Fisher diagonal and its weighted parameter center."""

    def __init__(self, cfg, *, strength):
        super().__init__(cfg)
        self.strength = strength
        template = parameters_to_vector(self.parameters()).detach()
        self.register_buffer("precision", torch.zeros_like(template))
        self.register_buffer("center", torch.zeros_like(template))

    def objective(self, x, y):
        mse = F.mse_loss(self(x), y.reshape(-1))
        # The penalty is zero on the first task.
        delta = parameters_to_vector(self.parameters()) - self.center
        penalty = torch.dot(self.precision, delta.square())
        return mse + self.strength * penalty / 2

    @torch.enable_grad()
    def fisher_diagonal(self, x_train, y_train):
        """Empirical Fisher for a unit-variance Gaussian on normalized SOH."""
        params = tuple(self.parameters())
        fisher = torch.zeros_like(self.precision)
        targets = y_train.reshape(-1)
        if not len(x_train) or len(x_train) != len(targets):
            raise ValueError("Provide one target per training sequence.")
        for x, y in zip(x_train, targets):
            nll = (self(x.unsqueeze(0))[0] - y).square() / 2
            gradients = torch.autograd.grad(nll, params)
            fisher.add_(parameters_to_vector(gradients).square())
        return fisher / len(x_train)

    def finish_task(self, x_train, y_train):
        """Consolidate the selected checkpoint using only current training data."""
        previous_mode = self.training
        self.eval()
        try:
            fisher = self.fisher_diagonal(x_train, y_train)
            anchor = parameters_to_vector(self.parameters()).detach()
            total = self.precision + fisher
            weighted = self.precision * self.center + fisher * anchor
            safe_total = torch.where(total > 0, total, torch.ones_like(total))
            self.center.copy_(weighted / safe_total)
            self.precision.copy_(total)
        finally:
            self.train(previous_mode)