#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "torch", "matplotlib"]
# ///

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# 1. Core Rational-Quadratic Spline Implementation
# =====================================================================


def rqs_1d(x, w, h, d, B=3.0):
    """
    Applies a 1D Rational-Quadratic Spline transformation to inputs x.
    Inputs outside [-B, B] are treated as identity mappings.

    x: (N,) input values
    w: (N, K) unnormalized bin widths
    h: (N, K) unnormalized bin heights
    d: (N, K-1) unnormalized internal derivatives
    """
    inside_mask = (x >= -B) & (x <= B)
    y = x.clone()
    log_det = torch.zeros_like(x)

    if not inside_mask.any():
        return y, log_det

    # Filter only elements inside the bounding box [-B, B]
    xs = x[inside_mask]
    ws = F.softmax(w[inside_mask], dim=-1) * (2 * B)
    hs = F.softmax(h[inside_mask], dim=-1) * (2 * B)
    ds = F.softplus(d[inside_mask]) + 1e-4  # Ensure positive derivatives

    # Pad boundary derivatives with 1 to seamlessly match identity mapping outside [-B, B]
    ds_padded = torch.cat(
        [
            torch.ones(ds.shape[0], 1, device=x.device),
            ds,
            torch.ones(ds.shape[0], 1, device=x.device),
        ],
        dim=-1,
    )

    # Compute knot locations
    cum_widths = torch.cumsum(ws, dim=-1)
    cum_widths = F.pad(cum_widths, (1, 0), value=0) - B
    cum_heights = torch.cumsum(hs, dim=-1)
    cum_heights = F.pad(cum_heights, (1, 0), value=0) - B

    # Find the correct bin index for each sample
    idx = torch.searchsorted(cum_widths, xs.unsqueeze(-1)).squeeze(-1) - 1
    idx = torch.clamp(idx, 0, ws.shape[-1] - 1)

    # Gather bin boundaries and values
    x_k = torch.gather(cum_widths, 1, idx.unsqueeze(-1)).squeeze(-1)
    x_kp1 = torch.gather(cum_widths, 1, (idx + 1).unsqueeze(-1)).squeeze(-1)
    y_k = torch.gather(cum_heights, 1, idx.unsqueeze(-1)).squeeze(-1)
    y_kp1 = torch.gather(cum_heights, 1, (idx + 1).unsqueeze(-1)).squeeze(-1)

    w_k = x_kp1 - x_k
    h_k = y_kp1 - y_k
    s_k = h_k / w_k  # Slope of the line connecting knots

    d_k = torch.gather(ds_padded, 1, idx.unsqueeze(-1)).squeeze(-1)
    d_kp1 = torch.gather(ds_padded, 1, (idx + 1).unsqueeze(-1)).squeeze(-1)

    # Normalize coordinates within the chosen bin
    xi = (xs - x_k) / w_k

    # Evaluate Rational-Quadratic formula
    num = h_k * (s_k * xi**2 + d_k * xi * (1 - xi))
    den = s_k + (d_kp1 + d_k - 2 * s_k) * xi * (1 - xi)
    y[inside_mask] = y_k + num / den

    # Compute analytical derivative log|dy/dx|
    deriv_num = s_k**2 * (d_kp1 * xi**2 + 2 * s_k * xi * (1 - xi) + d_k * (1 - xi) ** 2)
    deriv_den = den**2
    deriv = deriv_num / deriv_den

    log_det[inside_mask] = torch.log(deriv)
    return y, log_det


# =====================================================================
# 2. Coupling Layers & Flow Architecture
# =====================================================================


class SplineCouplingLayer(nn.Module):
    def __init__(self, split_dim, hidden_dim=64, num_bins=8, B=3.0):
        super().__init__()
        self.split_dim = split_dim  # Dimension that stays fixed (0 or 1)
        self.num_bins = num_bins
        self.B = B

        # Predicts spline parameters for the modified dimension based on the fixed dimension
        self.nn = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3 * num_bins - 1),
        )

    def forward(self, x):
        x1 = x[:, self.split_dim]
        x2 = x[:, 1 - self.split_dim]

        # Predict parameters
        params = self.nn(x1.unsqueeze(-1))
        w = params[:, : self.num_bins]
        h = params[:, self.num_bins : 2 * self.num_bins]
        d = params[:, 2 * self.num_bins :]

        # Transform x2 conditioned on x1
        y2, log_det = rqs_1d(x2, w, h, d, B=self.B)

        # Reconstruct full 2D vector
        if self.split_dim == 0:
            y = torch.stack([x1, y2], dim=1)
        else:
            y = torch.stack([y2, x1], dim=1)

        return y, log_det


class NeuralSplineFlow2D(nn.Module):
    def __init__(self, couplings=4, hidden_dim=64, num_bins=8, B=3.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SplineCouplingLayer(
                    split_dim=i % 2, hidden_dim=hidden_dim, num_bins=num_bins, B=B
                )
                for i in range(couplings)
            ]
        )

    def forward(self, x):
        log_det_total = torch.zeros(x.shape[0], device=x.device)
        out = x
        for layer in self.layers:
            out, log_det = layer(out)
            log_det_total += log_det
        return out, log_det_total

    def log_prob(self, x):
        z, log_det = self.forward(x)
        # Standard Normal Prior Density
        log_prior = -0.5 * torch.sum(z**2, dim=-1) - np.log(2 * np.pi)
        return log_prior + log_det


# =====================================================================
# 3. Data Generation & Model Training
# =====================================================================


def generate_bimodal_data(n_samples=3000):
    """Generates two distinct Gaussian blobs as a target density."""
    tensors = []

    # Random blobs
    tensors.append(torch.randn(n_samples, 2) * 0.35 + torch.tensor([-1.2, -1.2]))
    tensors.append(
        torch.randn(n_samples, 2) * torch.tensor([0.4, 0.1]) + torch.tensor([1.2, 1.2])
    )
    # Random line
    # tensors.append(torch.tensor([[-0.2, -0.2]]) + torch.rand(n_samples)[:, None] * torch.tensor([0.5, 0.3])[None, :])

    samples = torch.cat(tensors)
    perm = torch.randperm(len(samples))
    return samples[perm]


# Training Initialization
torch.manual_seed(42)
X_train = generate_bimodal_data()

model = NeuralSplineFlow2D(couplings=2, hidden_dim=64, num_bins=8, B=3.0)
optimizer = torch.optim.Adam(model.parameters())

print("Training Neural Spline Flow...")
for epoch in range(300):
    X_train = generate_bimodal_data()  # New data each epoch
    optimizer.zero_grad()
    loss = -model.log_prob(X_train).mean()
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch {epoch:3d} | Negative Log-Likelihood: {loss.item():.4f}")


# =====================================================================
# 4. Grid Evaluation & Visualizations
# =====================================================================

# Setup evaluation grid
grid_size = 150
range_axis = np.linspace(-3, 3, grid_size)
X_grid, Y_grid = np.meshgrid(range_axis, range_axis)
xy_grid = np.stack([X_grid.ravel(), Y_grid.ravel()], axis=1)
xy_tensor = torch.tensor(xy_grid, dtype=torch.float32)

with torch.no_grad():
    pdf_2d = torch.exp(model.log_prob(xy_tensor)).reshape(grid_size, grid_size).numpy()

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 3: Full 2D PDF Contour Map
ax = axes[0]
contour = ax.contourf(X_grid, Y_grid, pdf_2d, levels=30, cmap="viridis")
ax.scatter(
    X_train[:50, 0],
    X_train[:50, 1],
    color="white",
    s=3,
    alpha=0.4,
    label="True Data (Subset)",
)
ax.set_title("RQ-NSF")
ax.set_xlabel("Dimension X")
ax.set_ylabel("Dimension Y")
ax.legend()
fig.colorbar(contour, ax=ax, label="Density Valuation")

plt.tight_layout()
plt.show()
