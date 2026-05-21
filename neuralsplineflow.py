#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "torch", "matplotlib", "pillow", "requests"]
# ///

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image
import requests
from io import BytesIO

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

# =====================================================================
# 1. Core Transformations
# =====================================================================


def rqs_1d(x, w, h, d, B=3.0):
    """1D Rational-Quadratic Spline transformation."""
    inside_mask = (x >= -B) & (x <= B)
    y = x.clone()
    log_det = torch.zeros_like(x)

    if not inside_mask.any():
        return y, log_det

    xs = x[inside_mask]
    ws = F.softmax(w[inside_mask], dim=-1) * (2 * B)
    hs = F.softmax(h[inside_mask], dim=-1) * (2 * B)
    ds = F.softplus(d[inside_mask]) + 1e-4

    ds_padded = torch.cat(
        [
            torch.ones(ds.shape[0], 1, device=x.device),
            ds,
            torch.ones(ds.shape[0], 1, device=x.device),
        ],
        dim=-1,
    )

    cum_widths = torch.cumsum(ws, dim=-1)
    cum_widths = F.pad(cum_widths, (1, 0), value=0) - B
    cum_heights = torch.cumsum(hs, dim=-1)
    cum_heights = F.pad(cum_heights, (1, 0), value=0) - B

    idx = torch.searchsorted(cum_widths, xs.unsqueeze(-1)).squeeze(-1) - 1
    idx = torch.clamp(idx, 0, ws.shape[-1] - 1)

    x_k = torch.gather(cum_widths, 1, idx.unsqueeze(-1)).squeeze(-1)
    x_kp1 = torch.gather(cum_widths, 1, (idx + 1).unsqueeze(-1)).squeeze(-1)
    y_k = torch.gather(cum_heights, 1, idx.unsqueeze(-1)).squeeze(-1)
    y_kp1 = torch.gather(cum_heights, 1, (idx + 1).unsqueeze(-1)).squeeze(-1)

    w_k = x_kp1 - x_k
    h_k = y_kp1 - y_k
    s_k = h_k / w_k

    d_k = torch.gather(ds_padded, 1, idx.unsqueeze(-1)).squeeze(-1)
    d_kp1 = torch.gather(ds_padded, 1, (idx + 1).unsqueeze(-1)).squeeze(-1)

    xi = (xs - x_k) / w_k

    num = h_k * (s_k * xi**2 + d_k * xi * (1 - xi))
    den = s_k + (d_kp1 + d_k - 2 * s_k) * xi * (1 - xi)
    y[inside_mask] = y_k + num / den

    deriv_num = s_k**2 * (d_kp1 * xi**2 + 2 * s_k * xi * (1 - xi) + d_k * (1 - xi) ** 2)
    deriv_den = den**2
    deriv = deriv_num / deriv_den

    log_det[inside_mask] = torch.log(deriv)
    return y, log_det


# =====================================================================
# 2. Unified Flow Architecture
# =====================================================================


class FlowLayer(nn.Module):
    def __init__(self, arch, trans, cond_dim, hidden_dim=64, num_bins=8, B=3.0):
        super().__init__()
        self.arch = arch  # 'coupling' or 'autoregressive'
        self.trans = trans  # 'affine' or 'spline'
        self.cond_dim = cond_dim
        self.mod_dim = 1 - cond_dim
        self.num_bins = num_bins
        self.B = B

        out_dim = 2 if trans == "affine" else 3 * num_bins - 1

        self.nn = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

        # Initialize to Identity Mapping
        nn.init.zeros_(self.nn[-1].weight)
        nn.init.zeros_(self.nn[-1].bias)

        if trans == "spline":
            # softplus(0.5413) approx 1.0 (identity derivative)
            self.nn[-1].bias.data[2 * num_bins :].fill_(0.5413)

        # Autoregressive architecture requires unconditional parameters for the 1st dimension
        if arch == "autoregressive":
            self.uncond_params = nn.Parameter(torch.zeros(1, out_dim))
            if trans == "spline":
                self.uncond_params.data[:, 2 * num_bins :].fill_(0.5413)

    def apply_trans(self, x, params):
        if self.trans == "affine":
            s, t = params[:, 0], params[:, 1]
            y = x * torch.exp(s) + t
            return y, s  # log_det is simply s
        else:
            w = params[:, : self.num_bins]
            h = params[:, self.num_bins : 2 * self.num_bins]
            d = params[:, 2 * self.num_bins :]
            return rqs_1d(x, w, h, d, B=self.B)

    def forward(self, x):
        x_cond = x[:, self.cond_dim]
        x_mod = x[:, self.mod_dim]

        # 1. Evaluate Conditioned Dimension
        if self.arch == "autoregressive":
            # Autoregressive flow:
            # y0 = t(x0 | theta0)
            # y1 = t(x1 | theta1(x0))
            # y2 = t(x2 | theta2(x0, x1))
            # ...
            # For better parallelization, theta can be computed using MADE-style masking
            params_cond = self.uncond_params.expand(x.shape[0], -1)
            y_cond, log_det_cond = self.apply_trans(x_cond, params_cond)
        else:
            # Coupling flow:
            # y0 = x0 (identity)
            # y1 = t(x1 | theta1(x0))
            # y2 = t(x2 | theta2(x0))
            # ...
            y_cond, log_det_cond = x_cond, torch.zeros_like(x_cond)

        # 2. Evaluate Modified Dimension
        params_mod = self.nn(x_cond.unsqueeze(-1))
        y_mod, log_det_mod = self.apply_trans(x_mod, params_mod)

        # 3. Reconstruct
        y = torch.zeros_like(x)
        y[:, self.cond_dim] = y_cond
        y[:, self.mod_dim] = y_mod

        return y, log_det_cond + log_det_mod


class NormalizingFlow(nn.Module):
    def __init__(self, arch, trans, num_layers=4, hidden_dim=64, num_bins=8, B=3.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                FlowLayer(
                    arch,
                    trans,
                    cond_dim=i % 2,
                    hidden_dim=hidden_dim,
                    num_bins=num_bins,
                    B=B,
                )
                for i in range(num_layers)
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
        log_prior = -0.5 * torch.sum(z**2, dim=-1) - np.log(2 * np.pi)
        return log_prior + log_det


# =====================================================================
# 3. Data Generation & Setup
# =====================================================================


def generate_bimodal_data(n_samples, device):
    tensors = [
        torch.randn(n_samples, 2, device=device) * 0.35
        + torch.tensor([-1.2, -1.2], device=device),
        torch.randn(n_samples, 2, device=device)
        * torch.tensor([0.4, 0.1], device=device)
        + torch.tensor([1.2, 1.2], device=device),
        torch.tensor([[-0.2, -0.2]], device=device)
        + torch.rand(n_samples, device=device)[:, None]
        * torch.tensor([0.5, 0.3], device=device)[None, :],
    ]
    samples = torch.cat(tensors)
    return samples[torch.randperm(len(samples))]


def load_image_as_pdf(image_path_or_url, resample_size=(256, 256)):
    """Loads an image, converts to grayscale, and normalizes it into a 2D PDF."""
    if image_path_or_url.startswith(("http://", "https://")):
        response = requests.get(image_path_or_url)
        img = Image.open(BytesIO(response.content))
    else:
        img = Image.open(image_path_or_url)

    # Convert to grayscale, resize for speed, and turn into a numpy array
    img = img.convert("L").resize(resample_size)
    pdf = np.array(img, dtype=np.float32)

    # Add a tiny epsilon to prevent division by zero in pure black areas
    pdf += 1e-5

    # Normalize so everything integrates to 1.0
    pdf /= pdf.sum()
    return torch.tensor(pdf)


def sample_from_2d_pdf(pdf, num_samples):
    """Samples continuous coordinates (x, y) from a 2D PDF grid using Inverse CDF."""
    H, W = pdf.shape
    device = pdf.device

    # 1. Compute Marginal distribution for Y (rows)
    p_y = pdf.sum(dim=1)  # Shape: (H,)
    cdf_y = torch.cumsum(p_y, dim=0)  # Shape: (H,)

    # 2. Compute Conditional distributions for X given Y
    # Divide each row by its sum so every individual row integrates to 1
    p_x_given_y = pdf / p_y.unsqueeze(1)  # Shape: (H, W)
    cdf_x_given_y = torch.cumsum(p_x_given_y, dim=1)  # Shape: (H, W)

    # --- Draw Samples ---
    # Sample uniform random numbers for inverse transform
    u_y = torch.rand(num_samples, device=device)
    u_x = torch.rand(num_samples, device=device)

    # Find row indices (Y) where the uniform value falls in the CDF
    idx_y = torch.searchsorted(cdf_y, u_y)
    idx_y = torch.clamp(idx_y, 0, H - 1)

    # Gather the specific X-CDFs corresponding to our chosen Y rows
    relevant_x_cdfs = cdf_x_given_y[idx_y]  # Shape: (num_samples, W)

    # Find column indices (X) inside those specific rows
    # searchsorted along rows requires a row-by-row approach or explicit trick:
    # Because searchsorted needs a 2D broadcasted query, we can use an item-wise lookup
    idx_x = torch.searchsorted(relevant_x_cdfs, u_x.unsqueeze(-1)).squeeze(-1)
    idx_x = torch.clamp(idx_x, 0, W - 1)

    # 3. Add uniform noise within the pixel box to make coordinates continuous
    y_continuous = idx_y.float() + torch.rand(num_samples, device=device)
    x_continuous = idx_x.float() + torch.rand(num_samples, device=device)

    # Map grid coordinates [0, H] and [0, W] to normalized space e.g. [-3, 3]
    y_norm = -1.0 * (
        (y_continuous / H) * 6.0 - 3.0
    )  # Invert Y so top of image is positive Y
    x_norm = (x_continuous / W) * 6.0 - 3.0

    return torch.stack([x_norm, y_norm], dim=1)


pdf_grid = load_image_as_pdf("einstein.jpg", resample_size=(200, 200)).to(device)


def generate_data(num_samples, device):
    # return generate_bimodal_data(num_samples, device)
    pdf = pdf_grid if pdf_grid.device == device else pdf_grid.to(device)
    return sample_from_2d_pdf(pdf, num_samples)


combinations = {
    "Coupling + Affine": ("coupling", "affine"),
    "Coupling + RQ-NSF": ("coupling", "spline"),
    "Autoregressive + Affine": ("autoregressive", "affine"),
    "Autoregressive + RQ-NSF": ("autoregressive", "spline"),
}

layer_depths = [1, 2, 4]
results = {}
EPOCHS = 200
TRAIN_SAMPLES = 2048
VAL_SAMPLES = 512
X_val = generate_data(VAL_SAMPLES, device)

# =====================================================================
# 4. Modified Training Loop with Timing
# =====================================================================

print(
    f"{'Configuration':<25} | {'Layers':<6} | {'Time (s)':<8} | {'Train NLL':<10} | {'Val NLL':<9}"
)
print("-" * 80)

for name, (arch, trans) in combinations.items():
    for layers in layer_depths:
        model = NormalizingFlow(
            arch, trans, num_layers=layers, hidden_dim=64, num_bins=8
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

        # Timing start
        start_time = time.time()

        train_losses = []
        val_losses = []

        for epoch in range(EPOCHS):
            X_train = generate_data(TRAIN_SAMPLES, device)
            optimizer.zero_grad()
            train_loss = -model.log_prob(X_train).mean()
            train_loss.backward()
            optimizer.step()

            with torch.no_grad():
                val_loss = -model.log_prob(X_val).mean()

            train_losses.append(train_loss.item())
            val_losses.append(val_loss.item())

        end_time = time.time()
        elapsed = end_time - start_time

        # Save results
        results[(name, layers)] = (
            model,
            train_losses[-1],
            val_losses[-1],
            elapsed,
            train_losses,
            val_losses,
        )

        print(
            f"{name:<25} | {layers:<6d} | {elapsed:<8.2f} | {train_losses[-1]:<10.4f} | {val_losses[-1]:.4f}"
        )


# =====================================================================
# 5. Loss History Visualization
# =====================================================================

fig_loss, axes_loss = plt.subplots(
    len(layer_depths), len(combinations), figsize=(18, 10), sharex=True
)

for row_idx, layers in enumerate(layer_depths):
    for col_idx, name in enumerate(combinations.keys()):
        ax = axes_loss[row_idx, col_idx]
        _, _, _, _, train_hist, val_hist = results[(name, layers)]

        ax.plot(train_hist, label="train", linewidth=1.2)
        ax.plot(val_hist, label="val", linewidth=1.2)
        ax.grid(alpha=0.3, linewidth=0.5)

        if row_idx == 0:
            ax.set_title(name, fontsize=12, pad=10, fontweight="bold")
        if col_idx == 0:
            ax.set_ylabel(f"{layers} Layer(s)\nNLL", fontsize=10)
        else:
            ax.set_ylabel("")

        if row_idx == len(layer_depths) - 1:
            ax.set_xlabel("Epoch", fontsize=10)
        else:
            ax.set_xlabel("")

        if row_idx == 0 and col_idx == 0:
            ax.legend(fontsize=8, loc="upper right")

plt.suptitle(
    f"Training vs Validation NLL per Epoch ({EPOCHS} Epochs)",
    fontsize=16,
    y=0.98,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("loss_history_grid.pdf")
# plt.show()


# =====================================================================
# 6. Grid Evaluation & Matrix Visualization (3 x 4)
# =====================================================================

grid_size = 150
range_axis = np.linspace(-3, 3, grid_size)
X_grid, Y_grid = np.meshgrid(range_axis, range_axis)
xy_grid = np.stack([X_grid.ravel(), Y_grid.ravel()], axis=1)
xy_tensor = torch.tensor(xy_grid, dtype=torch.float32, device=device)

# Create 3 rows (for 1, 2, 4 layers) and 4 columns (for model architectures)
fig, axes = plt.subplots(len(layer_depths), len(combinations), figsize=(18, 13))

X_ref = generate_data(100, device)  # Subtle reference points

for row_idx, layers in enumerate(layer_depths):
    for col_idx, name in enumerate(combinations.keys()):
        ax = axes[row_idx, col_idx]
        model, train_loss, val_loss, elapsed_time, _, _ = results[(name, layers)]

        with torch.no_grad():
            pdf_2d = (
                torch.exp(model.log_prob(xy_tensor))
                .reshape(grid_size, grid_size)
                .cpu()
                .numpy()
            )

        contour = ax.contourf(X_grid, Y_grid, pdf_2d, levels=30, cmap="viridis")
        ax.scatter(
            X_ref[:, 0].cpu(),
            X_ref[:, 1].cpu(),
            color="white",
            s=2,
            alpha=0.2,
        )

        # Label rows and columns elegantly
        if row_idx == 0:
            ax.set_title(name, fontsize=13, pad=15, fontweight="bold")
        if col_idx == 0:
            ax.set_ylabel(f"{layers} Layer(s)\n\nDimension Y", fontsize=11)
        else:
            ax.set_ylabel("")

        if row_idx == len(layer_depths) - 1:
            ax.set_xlabel("Dimension X", fontsize=10)
        else:
            ax.set_xlabel("")

        # Display timing info inside each subplot box
        ax.text(
            0.05,
            0.05,
            f"Time: {elapsed_time:.2f}s, Train: {train_loss:.4f}, Val: {val_loss:.4f}",
            color="white",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(facecolor="black", alpha=0.5, boxstyle="round,pad=0.3"),
        )

        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)

plt.suptitle(
    f"Normalizing Flows: Depth Comparison & Computational Run-times ({EPOCHS} Epochs)",
    fontsize=16,
    y=0.98,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("flow_comparison_with_timings.pdf")
# plt.show()
