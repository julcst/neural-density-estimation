#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "torch", "matplotlib", "pillow", "requests", "tqdm"]
# ///

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from tqdm import trange

from neuralsplineflow import ImagePdfSampler, NormalizingFlow, get_device, set_seed


def apply_fast_dev(cfg):
    cfg = cfg.copy()
    cfg["final_epochs"] = 25
    cfg["final_train_samples"] = 2000
    cfg["val_samples"] = 800
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Visualize spline flow fits.")
    parser.add_argument("--results", default="search_results.json")
    parser.add_argument("--image", default=None)
    parser.add_argument("--resample", type=int, nargs=2, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--val-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.results, "r", encoding="utf-8") as f:
        data = json.load(f)

    cfg = data.get("config", {})
    if os.getenv("FAST_DEV_RUN", "0") == "1":
        cfg = apply_fast_dev(cfg)
        print("FAST_DEV_RUN enabled: using short training.")

    image = args.image or data.get("image", "einstein.jpg")
    resample_size = (
        tuple(args.resample)
        if args.resample
        else tuple(data.get("resample_size", [200, 200]))
    )

    final_epochs = args.epochs or cfg.get("final_epochs", 50)
    train_samples = args.train_samples or cfg.get("final_train_samples", 4096)
    val_samples = args.val_samples or cfg.get("val_samples", 512)

    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.results))
    os.makedirs(output_dir, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")
    set_seed(args.seed)

    sampler = ImagePdfSampler(image, device, resample_size=resample_size)
    X_val = sampler.sample(val_samples)

    entries = data["results"]
    layer_depths = sorted({entry["num_layers"] for entry in entries})
    arch_order = ["coupling", "autoregressive"]
    arch_labels = {
        "coupling": "Coupling + RQ-NSF",
        "autoregressive": "Autoregressive + RQ-NSF",
    }

    trained = {}

    for entry in entries:
        arch = entry["arch"]
        layers = entry["num_layers"]
        best = entry["best"]

        model = NormalizingFlow(
            arch,
            entry["trans"],
            num_layers=layers,
            hidden_dim=best["hidden_dim"],
            hidden_layers=best["hidden_layers"],
            num_bins=best["num_bins"],
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=best["lr"])

        start_time = time.time()
        train_losses = []
        val_losses = []

        for _ in (t := trange(final_epochs)):
            model.train()
            X_train = sampler.sample(train_samples)
            optimizer.zero_grad()
            train_loss = -model.log_prob(X_train).mean()
            train_loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = -model.log_prob(X_val).mean()

            train_losses.append(train_loss.item())
            val_losses.append(val_loss.item())
            t.set_postfix({"train_nll": train_loss.item(), "val_nll": val_loss.item()})

        elapsed = time.time() - start_time

        trained[(arch, layers)] = {
            "model": model,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "elapsed": elapsed,
            "best": best,
        }

    # =====================================================================
    # 1. Loss History Visualization
    # =====================================================================

    fig_loss, axes_loss = plt.subplots(
        len(layer_depths), len(arch_order), figsize=(14, 10), sharex=True
    )

    for row_idx, layers in enumerate(layer_depths):
        for col_idx, arch in enumerate(arch_order):
            ax = axes_loss[row_idx, col_idx]
            entry = trained.get((arch, layers))
            if entry is None:
                ax.axis("off")
                continue

            ax.plot(entry["train_losses"], label="train", linewidth=1.2)
            ax.plot(entry["val_losses"], label="val", linewidth=1.2)
            ax.grid(alpha=0.3, linewidth=0.5)

            if row_idx == 0:
                ax.set_title(
                    arch_labels.get(arch, arch), fontsize=12, pad=10, fontweight="bold"
                )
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
        f"Training vs Validation NLL per Epoch ({final_epochs} Epochs)",
        fontsize=16,
        y=0.98,
        fontweight="bold",
    )
    plt.tight_layout()
    loss_path = os.path.join(output_dir, "loss_history_grid.pdf")
    plt.savefig(loss_path)

    # =====================================================================
    # 2. Grid Evaluation & Matrix Visualization
    # =====================================================================

    grid_size = 150
    range_axis = np.linspace(-3, 3, grid_size)
    X_grid, Y_grid = np.meshgrid(range_axis, range_axis)
    xy_grid = np.stack([X_grid.ravel(), Y_grid.ravel()], axis=1)
    xy_tensor = torch.tensor(xy_grid, dtype=torch.float32, device=device)

    fig, axes = plt.subplots(len(layer_depths), len(arch_order), figsize=(14, 12))

    X_ref = sampler.sample(5000)

    for row_idx, layers in enumerate(layer_depths):
        for col_idx, arch in enumerate(arch_order):
            ax = axes[row_idx, col_idx]
            entry = trained.get((arch, layers))
            if entry is None:
                ax.axis("off")
                continue

            model = entry["model"]
            best = entry["best"]

            with torch.no_grad():
                pdf_2d = (
                    torch.exp(model.log_prob(xy_tensor))
                    .reshape(grid_size, grid_size)
                    .cpu()
                    .numpy()
                )

            ax.contourf(X_grid, Y_grid, pdf_2d, levels=30, cmap="viridis")
            ax.scatter(
                X_ref[:, 0].cpu(),
                X_ref[:, 1].cpu(),
                color="white",
                s=2,
                alpha=0.2,
            )

            # Draw samples from the trained flow
            with torch.no_grad():
                flow_samples = model.sample(3000)
            ax.scatter(
                flow_samples[:, 0].cpu(),
                flow_samples[:, 1].cpu(),
                color="red",
                s=1,
                alpha=0.15,
            )

            if row_idx == 0:
                ax.set_title(
                    arch_labels.get(arch, arch), fontsize=13, pad=15, fontweight="bold"
                )
            if col_idx == 0:
                ax.set_ylabel(f"{layers} Layer(s)\n\nDimension Y", fontsize=11)
            else:
                ax.set_ylabel("")

            if row_idx == len(layer_depths) - 1:
                ax.set_xlabel("Dimension X", fontsize=10)
            else:
                ax.set_xlabel("")

            ax.text(
                0.05,
                0.05,
                "\n".join(
                    [
                        f"Time: {entry['elapsed']:.2f}s",
                        f"Train: {entry['train_losses'][-1]:.4f}, Val: {entry['val_losses'][-1]:.4f}",
                        f"HD:{best['hidden_dim']} HL:{best['hidden_layers']} B:{best['num_bins']} LR:{best['lr']:.1e}",
                        f"Samples: 3000",
                    ]
                ),
                color="white",
                transform=ax.transAxes,
                fontsize=9,
                bbox=dict(facecolor="black", alpha=0.5, boxstyle="round,pad=0.3"),
            )

            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)

    plt.suptitle(
        f"Normalizing Flows: Depth Comparison & Computational Run-times ({final_epochs} Epochs)",
        fontsize=16,
        y=0.98,
        fontweight="bold",
    )
    plt.tight_layout()
    flow_path = os.path.join(output_dir, "flow_comparison_with_timings.pdf")
    plt.savefig(flow_path)

    print(f"Saved loss history to {loss_path}")
    print(f"Saved density grid to {flow_path}")


if __name__ == "__main__":
    main()
