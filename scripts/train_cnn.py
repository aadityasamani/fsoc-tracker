"""Trains the beacon heatmap CNN entirely on simulator-generated synthetic
data (src/dataset.py) -- no external dataset or manual labeling required.

Run from the project root:
    venv\\Scripts\\python.exe scripts\\train_cnn.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.cnn_detector import BeaconHeatmapNet, MODEL_PATH, NET_W, NET_H
from src.dataset import generate_batch

N_TRAIN = 1600
N_VAL = 200
EPOCHS = 16
BATCH_SIZE = 32
LR = 1.5e-3


def peak_positions(heatmaps):
    """(N,1,H,W) -> (N,2) argmax (y,x) per sample."""
    n = heatmaps.shape[0]
    flat = heatmaps.reshape(n, -1)
    idx = flat.argmax(axis=1)
    ys, xs = np.unravel_index(idx, heatmaps.shape[2:])
    return np.stack([ys, xs], axis=1)


def mean_position_error(pred_np, target_np, has_target_mask):
    if not has_target_mask.any():
        return float("nan")
    p = peak_positions(pred_np[has_target_mask])
    t = peak_positions(target_np[has_target_mask])
    return float(np.mean(np.hypot(p[:, 0] - t[:, 0], p[:, 1] - t[:, 1])))


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    print(f"generating {N_TRAIN} train + {N_VAL} val synthetic samples "
          f"(simulator-rendered, this is the slow part)...")
    t0 = time.time()
    x_train, y_train = generate_batch(N_TRAIN)
    x_val, y_val = generate_batch(N_VAL)
    print(f"  done in {time.time() - t0:.1f}s")

    val_has_target = y_val.max(axis=(1, 2, 3)) > 0.3
    print(f"  train target-present frac: {(y_train.max(axis=(1,2,3))>0.3).mean():.2f}, "
          f"val: {val_has_target.mean():.2f}")

    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    x_val_t = torch.from_numpy(x_val)
    y_val_t = torch.from_numpy(y_val)

    model = BeaconHeatmapNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    def weighted_mse(pred, target, pos_weight=25.0):
        # Positive (beacon) pixels are a tiny fraction of a 160x120 heatmap;
        # plain MSE is trivially minimized by predicting near-zero
        # everywhere, which is exactly what an earlier version of this
        # script collapsed to (val loss/error frozen across epochs). Up-
        # weighting pixels near the true target forces the network to
        # actually fit the peak instead of just the background.
        weight = 1.0 + pos_weight * target
        return (weight * (pred - target) ** 2).mean()

    n = x_train_t.shape[0]
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb, yb = x_train_t[idx], y_train_t[idx]
            pred = model(xb)
            loss = weighted_mse(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * xb.shape[0]
        epoch_loss /= n

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val_t).numpy()
        val_loss = float(np.mean((val_pred - y_val) ** 2))
        val_err_px = mean_position_error(val_pred, y_val, val_has_target)
        elapsed = time.time() - t0
        print(f"epoch {epoch:2d}/{EPOCHS}  train_mse {epoch_loss:.5f}  "
              f"val_mse {val_loss:.5f}  val_pos_err_netpx {val_err_px:.2f}  "
              f"elapsed {elapsed:.1f}s")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"saved weights to {MODEL_PATH}")

    # headline validation metrics for the technical report / pitch
    model.eval()
    with torch.no_grad():
        val_pred = model(x_val_t).numpy()

    # scale net-resolution pixel error to full FOV pixel error for
    # comparability with the classical detector's error metric
    fov_w, fov_h = 400, 300
    scale = np.hypot(fov_w / NET_W, fov_h / NET_H)
    overall_err_net = mean_position_error(val_pred, y_val, val_has_target)
    print(f"\nFinal validation mean position error: "
          f"{overall_err_net:.2f} net-px ({overall_err_net * scale:.1f} FOV-px equiv), "
          f"n={val_has_target.sum()} target-present val samples")


if __name__ == "__main__":
    main()
