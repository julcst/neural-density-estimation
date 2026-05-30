#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "torch", "matplotlib", "pillow", "requests", "tqdm"]
# ///

"""Train a flow on an image PDF, then generate and visualize samples."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import trange

from neuralsplineflow import (
    ImagePdfSampler,
    NormalizingFlow,
    generate_bimodal_data,
    get_device,
    set_seed,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="einstein.jpg")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="sampling_demo.pdf")
    args = parser.parse_args()

    device = get_device()
    set_seed(args.seed)

    # --- Train a quick flow ---
    sampler = ImagePdfSampler(args.image, device)
    model = NormalizingFlow("coupling", "spline", num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    for epoch in (t := trange(args.epochs)):
        model.train()
        X = sampler.sample(args.batch_size)
        optimizer.zero_grad()
        loss = -model.log_prob(X).mean()
        loss.backward()
        optimizer.step()
        t.set_postfix({"nll": loss.item()})

    # --- Sample from the trained flow ---
    model.eval()
    with torch.no_grad():
        flow_samples = model.sample(5000)

    # --- Compare: reference data vs flow samples ---
    ref_samples = sampler.sample(5000)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(ref_samples[:, 0].cpu(), ref_samples[:, 1].cpu(), s=2, alpha=0.4)
    axes[0].set_title("Reference (image PDF)", fontweight="bold")
    axes[0].set_xlim(-3, 3)
    axes[0].set_ylim(-3, 3)
    axes[0].set_aspect("equal")

    axes[1].scatter(
        flow_samples[:, 0].cpu(),
        flow_samples[:, 1].cpu(),
        s=2,
        alpha=0.4,
        color="crimson",
    )
    axes[1].set_title("Flow samples (generated)", fontweight="bold")
    axes[1].set_xlim(-3, 3)
    axes[1].set_ylim(-3, 3)
    axes[1].set_aspect("equal")

    plt.tight_layout()
    plt.savefig(args.output)
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
