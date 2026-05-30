import random
from io import BytesIO

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DEFAULT_MIN_BIN_WIDTH = 1e-3
DEFAULT_MIN_BIN_HEIGHT = 1e-3
DEFAULT_MIN_DERIVATIVE = 1e-3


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


def _searchsorted(bin_locations, inputs):
    idx = torch.sum(inputs[..., None] >= bin_locations, dim=-1) - 1
    return idx.clamp(min=0, max=bin_locations.shape[-1] - 2)


def unconstrained_rational_quadratic_spline(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    tails="linear",
    tail_bound=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
):
    inside_interval_mask = (inputs >= -tail_bound) & (inputs <= tail_bound)
    outside_interval_mask = ~inside_interval_mask

    outputs = torch.zeros_like(inputs)
    logabsdet = torch.zeros_like(inputs)

    if tails == "linear":
        unnormalized_derivatives = F.pad(unnormalized_derivatives, pad=(1, 1))
        constant = np.log(np.exp(1 - min_derivative) - 1)
        unnormalized_derivatives[..., 0] = constant
        unnormalized_derivatives[..., -1] = constant

        outputs[outside_interval_mask] = inputs[outside_interval_mask]
        logabsdet[outside_interval_mask] = 0
    else:
        raise RuntimeError(f"{tails} tails are not implemented.")

    outputs[inside_interval_mask], logabsdet[inside_interval_mask] = (
        rational_quadratic_spline(
            inputs=inputs[inside_interval_mask],
            unnormalized_widths=unnormalized_widths[inside_interval_mask, :],
            unnormalized_heights=unnormalized_heights[inside_interval_mask, :],
            unnormalized_derivatives=unnormalized_derivatives[inside_interval_mask, :],
            inverse=inverse,
            left=-tail_bound,
            right=tail_bound,
            bottom=-tail_bound,
            top=tail_bound,
            min_bin_width=min_bin_width,
            min_bin_height=min_bin_height,
            min_derivative=min_derivative,
        )
    )

    return outputs, logabsdet


def rational_quadratic_spline(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    left=0.0,
    right=1.0,
    bottom=0.0,
    top=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
):
    if torch.min(inputs) < left or torch.max(inputs) > right:
        raise ValueError("Inputs outside spline domain")

    num_bins = unnormalized_widths.shape[-1]

    if min_bin_width * num_bins > 1.0:
        raise ValueError("Minimal bin width too large for the number of bins")
    if min_bin_height * num_bins > 1.0:
        raise ValueError("Minimal bin height too large for the number of bins")

    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    if inverse:
        bin_idx = _searchsorted(cumheights, inputs)[..., None]
    else:
        bin_idx = _searchsorted(cumwidths, inputs)[..., None]

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)

        discriminant = b.pow(2) - 4 * a * c
        root = (2 * c) / (-b - torch.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths

        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
            * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * root.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        return outputs, -logabsdet

    theta = (inputs - input_cumwidths) / input_bin_widths
    theta_one_minus_theta = theta * (1 - theta)

    numerator = input_heights * (
        input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
    )
    denominator = input_delta + (
        (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
        * theta_one_minus_theta
    )
    outputs = input_cumheights + numerator / denominator

    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * theta.pow(2)
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - theta).pow(2)
    )
    logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

    return outputs, logabsdet


def rqs_1d(x, w, h, d, B=3.0, inverse=False):
    """1D Rational-Quadratic Spline transformation (forward or inverse)."""
    return unconstrained_rational_quadratic_spline(
        inputs=x,
        unnormalized_widths=w,
        unnormalized_heights=h,
        unnormalized_derivatives=d,
        inverse=inverse,
        tails="linear",
        tail_bound=B,
        min_bin_width=DEFAULT_MIN_BIN_WIDTH,
        min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
        min_derivative=DEFAULT_MIN_DERIVATIVE,
    )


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

    def apply_trans(self, x, params, inverse=False):
        if self.trans == "affine":
            s, t = params[:, 0], params[:, 1]
            if inverse:
                return (x - t) * torch.exp(-s), -s
            return x * torch.exp(s) + t, s  # log_det is s
        w = params[:, : self.num_bins]
        h = params[:, self.num_bins : 2 * self.num_bins]
        d = params[:, 2 * self.num_bins :]
        return rqs_1d(x, w, h, d, B=self.B, inverse=inverse)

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

    def inverse(self, y):
        """Inverse transform: latent → data."""
        y_cond = y[:, self.cond_dim]
        y_mod = y[:, self.mod_dim]

        if self.arch == "autoregressive":
            params_cond = self.uncond_params.expand(y.shape[0], -1)
            x_cond, log_det_cond = self.apply_trans(y_cond, params_cond, inverse=True)
        else:
            x_cond, log_det_cond = y_cond, torch.zeros_like(y_cond)

        params_mod = self.nn(x_cond.unsqueeze(-1))
        x_mod, log_det_mod = self.apply_trans(y_mod, params_mod, inverse=True)

        x = torch.zeros_like(y)
        x[:, self.cond_dim] = x_cond
        x[:, self.mod_dim] = x_mod
        return x, log_det_cond + log_det_mod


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

    def sample(self, num_samples):
        """Draw samples from the trained flow: z ~ N(0,1) → invert layers."""
        z = torch.randn(num_samples, 2, device=next(self.parameters()).device)
        x = z
        log_det = torch.zeros(num_samples, device=x.device)
        for layer in reversed(self.layers):
            x, ld = layer.inverse(x)
            log_det += ld
        return x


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
