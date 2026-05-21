#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "torch", "pillow", "requests", "tqdm"]
# ///

import argparse
import itertools
import json
import os
import random
import time

import numpy as np
import torch

from tqdm import tqdm

from neuralsplineflow import ImagePdfSampler, NormalizingFlow, get_device, set_seed


def build_search_grid(trans, cfg):
    if trans == "spline":
        bins = cfg["num_bins_list"]
    else:
        bins = [cfg["num_bins_list"][0]]

    grid = list(
        itertools.product(
            cfg["hidden_dims"], cfg["hidden_layers_list"], bins, cfg["lr_list"]
        )
    )
    if cfg["max_trials_per_cell"] and cfg["max_trials_per_cell"] < len(grid):
        random.shuffle(grid)
        grid = grid[: cfg["max_trials_per_cell"]]
    return grid


def apply_fast_dev(cfg):
    cfg = cfg.copy()
    cfg["max_trials_per_cell"] = 5
    cfg["search_epochs"] = 8
    cfg["final_epochs"] = 25
    cfg["search_train_samples"] = 800
    cfg["final_train_samples"] = 2000
    cfg["val_samples"] = 800
    return cfg


def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for spline flows."
    )
    parser.add_argument("--image", default="einstein.jpg")
    parser.add_argument("--resample", type=int, nargs=2, default=[200, 200])
    parser.add_argument("--output", default="search_results.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-trials-per-cell", type=int, default=None)
    parser.add_argument("--search-epochs", type=int, default=None)
    parser.add_argument("--final-epochs", type=int, default=None)
    parser.add_argument("--search-train-samples", type=int, default=None)
    parser.add_argument("--final-train-samples", type=int, default=None)
    parser.add_argument("--val-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = {
        "layer_depths": [2, 4, 8],
        "hidden_dims": [128, 256],
        "hidden_layers_list": [3, 6, 9],
        "num_bins_list": [16, 32],
        "lr_list": [5e-3],
        "max_trials_per_cell": 40,
        "search_epochs": 80,
        "final_epochs": 200,
        "search_train_samples": 3000,
        "final_train_samples": 4096,
        "val_samples": 1024,
    }

    if os.getenv("FAST_DEV_RUN", "0") == "1":
        cfg = apply_fast_dev(cfg)
        print("FAST_DEV_RUN enabled: using small search and short training.")

    for key, value in {
        "max_trials_per_cell": args.max_trials_per_cell,
        "search_epochs": args.search_epochs,
        "final_epochs": args.final_epochs,
        "search_train_samples": args.search_train_samples,
        "final_train_samples": args.final_train_samples,
        "val_samples": args.val_samples,
    }.items():
        if value is not None:
            cfg[key] = value

    device = get_device()
    print(f"Using device: {device}")
    set_seed(args.seed)

    sampler = ImagePdfSampler(args.image, device, resample_size=tuple(args.resample))
    X_val = sampler.sample(cfg["val_samples"])

    combinations = [
        ("Coupling + RQ-NSF", "coupling", "spline"),
        ("Autoregressive + RQ-NSF", "autoregressive", "spline"),
    ]

    print(
        f"{'Configuration':<25} | {'Layers':<6} | {'Time (s)':<8} | {'Train NLL':<10} | "
        f"{'Val NLL':<9} | {'HD':<4} | {'HL':<3} | {'Bins':<4} | {'LR':<7}"
    )
    print("-" * 104)

    results = []

    for name, arch, trans in combinations:
        for layers in cfg["layer_depths"]:
            search_grid = build_search_grid(trans, cfg)
            best = None
            trials = []

            for hidden_dim, hidden_layers, num_bins, lr in search_grid:
                model = NormalizingFlow(
                    arch,
                    trans,
                    num_layers=layers,
                    hidden_dim=hidden_dim,
                    hidden_layers=hidden_layers,
                    num_bins=num_bins,
                ).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                model.train()
                for _ in tqdm(range(cfg["search_epochs"])):
                    X_train = sampler.sample(cfg["search_train_samples"])
                    optimizer.zero_grad()
                    train_loss = -model.log_prob(X_train).mean()
                    train_loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_loss = -model.log_prob(X_val).mean().item()

                trial = {
                    "hidden_dim": hidden_dim,
                    "hidden_layers": hidden_layers,
                    "num_bins": num_bins,
                    "lr": lr,
                    "val_loss": val_loss,
                }
                trials.append(trial)

                if best is None or val_loss < best["val_loss"]:
                    best = trial

            model = NormalizingFlow(
                arch,
                trans,
                num_layers=layers,
                hidden_dim=best["hidden_dim"],
                hidden_layers=best["hidden_layers"],
                num_bins=best["num_bins"],
            ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=best["lr"])

            start_time = time.time()
            train_losses = []
            val_losses = []

            for _ in tqdm(range(cfg["final_epochs"])):
                model.train()
                X_train = sampler.sample(cfg["final_train_samples"])
                optimizer.zero_grad()
                train_loss = -model.log_prob(X_train).mean()
                train_loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_loss = -model.log_prob(X_val).mean()

                train_losses.append(train_loss.item())
                val_losses.append(val_loss.item())

            elapsed = time.time() - start_time

            results.append(
                {
                    "name": name,
                    "arch": arch,
                    "trans": trans,
                    "num_layers": layers,
                    "best": best,
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "elapsed": elapsed,
                    "trials": trials,
                }
            )

            print(
                f"{name:<25} | {layers:<6d} | {elapsed:<8.2f} | {train_losses[-1]:<10.4f} | "
                f"{val_losses[-1]:<9.4f} | {best['hidden_dim']:<4d} | {best['hidden_layers']:<3d} | "
                f"{best['num_bins']:<4d} | {best['lr']:<7.1e}"
            )

    output = {
        "config": cfg,
        "image": args.image,
        "resample_size": list(args.resample),
        "seed": args.seed,
        "results": results,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
