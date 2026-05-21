import random
from io import BytesIO

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_mlp(input_dim, hidden_dim, out_dim, hidden_layers):
    layers = []
    in_dim = input_dim
    for _ in range(hidden_layers):
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)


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
    def __init__(
        self,
        arch,
        trans,
        cond_dim,
        hidden_dim=64,
        hidden_layers=2,
        num_bins=8,
        B=3.0,
    ):
        super().__init__()
        self.arch = arch  # "coupling" or "autoregressive"
        self.trans = trans  # "affine" or "spline"
        self.cond_dim = cond_dim
        self.mod_dim = 1 - cond_dim
        self.num_bins = num_bins
        self.B = B

        out_dim = 2 if trans == "affine" else 3 * num_bins - 1

        self.nn = build_mlp(1, hidden_dim, out_dim, hidden_layers)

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
        w = params[:, : self.num_bins]
        h = params[:, self.num_bins : 2 * self.num_bins]
        d = params[:, 2 * self.num_bins :]
        return rqs_1d(x, w, h, d, B=self.B)

    def forward(self, x):
        x_cond = x[:, self.cond_dim]
        x_mod = x[:, self.mod_dim]

        # 1. Evaluate Conditioned Dimension
        if self.arch == "autoregressive":
            params_cond = self.uncond_params.expand(x.shape[0], -1)
            y_cond, log_det_cond = self.apply_trans(x_cond, params_cond)
        else:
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
    def __init__(
        self,
        arch,
        trans,
        num_layers=4,
        hidden_dim=64,
        hidden_layers=2,
        num_bins=8,
        B=3.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                FlowLayer(
                    arch,
                    trans,
                    cond_dim=i % 2,
                    hidden_dim=hidden_dim,
                    hidden_layers=hidden_layers,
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
# 3. Data Generation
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
        response = requests.get(image_path_or_url, timeout=30)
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
    p_x_given_y = pdf / p_y.unsqueeze(1)  # Shape: (H, W)
    cdf_x_given_y = torch.cumsum(p_x_given_y, dim=1)  # Shape: (H, W)

    # --- Draw Samples ---
    u_y = torch.rand(num_samples, device=device)
    u_x = torch.rand(num_samples, device=device)

    idx_y = torch.searchsorted(cdf_y, u_y)
    idx_y = torch.clamp(idx_y, 0, H - 1)

    relevant_x_cdfs = cdf_x_given_y[idx_y]  # Shape: (num_samples, W)

    idx_x = torch.searchsorted(relevant_x_cdfs, u_x.unsqueeze(-1)).squeeze(-1)
    idx_x = torch.clamp(idx_x, 0, W - 1)

    # 3. Add uniform noise within the pixel box to make coordinates continuous
    y_continuous = idx_y.float() + torch.rand(num_samples, device=device)
    x_continuous = idx_x.float() + torch.rand(num_samples, device=device)

    # Map grid coordinates [0, H] and [0, W] to normalized space e.g. [-3, 3]
    y_norm = -1.0 * ((y_continuous / H) * 6.0 - 3.0)
    x_norm = (x_continuous / W) * 6.0 - 3.0

    return torch.stack([x_norm, y_norm], dim=1)


class ImagePdfSampler:
    def __init__(self, image_path_or_url, device, resample_size=(200, 200)):
        self.device = device
        self.pdf = load_image_as_pdf(image_path_or_url, resample_size=resample_size).to(
            device
        )

    def sample(self, num_samples):
        return sample_from_2d_pdf(self.pdf, num_samples)
