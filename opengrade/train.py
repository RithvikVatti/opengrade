"""Train the local ColorMatchNet PyTorch model on the generated color-grade dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from opengrade.dataset import build_paired_dataset
from opengrade.neural_model import DEFAULT_WEIGHTS_PATH, build_torch_model, decode_raw_params


def _decode_raw_torch(raw: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(raw)
    out[:, 0:3] = 0.18 * torch.tanh(raw[:, 0:3])
    out[:, 3:6] = 1.0 + 0.35 * torch.tanh(raw[:, 3:6])
    out[:, 6:9] = 1.0 + 0.35 * torch.tanh(raw[:, 6:9])
    out[:, 9:15] = 0.10 * torch.tanh(raw[:, 9:15])
    out[:, 15:19] = 0.14 * torch.tanh(raw[:, 15:19])
    out[:, 19] = 1.0 + 0.50 * torch.tanh(raw[:, 19])
    return out


def train_model(
    num_pairs: int = 8000,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    out_path: Path = DEFAULT_WEIGHTS_PATH,
    samples_dir: Path | None = None,
) -> dict:
    """Generate dataset, train ColorMatchNet, and save weights."""
    torch.manual_seed(42)
    src_f, ref_f, targets = build_paired_dataset(num_pairs=num_pairs, samples_dir=samples_dir)

    split = int(0.9 * num_pairs)
    train_ds = TensorDataset(
        torch.from_numpy(src_f[:split]),
        torch.from_numpy(ref_f[:split]),
        torch.from_numpy(targets[:split]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(src_f[split:]),
        torch.from_numpy(ref_f[split:]),
        torch.from_numpy(targets[split:]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_torch_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for s_b, r_b, y_b in train_loader:
            s_b, r_b, y_b = s_b.to(device), r_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            pred = _decode_raw_torch(model(s_b, r_b))
            loss = loss_fn(pred, y_b)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * s_b.size(0)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for s_b, r_b, y_b in val_loader:
                s_b, r_b, y_b = s_b.to(device), r_b.to(device), y_b.to(device)
                pred = _decode_raw_torch(model(s_b, r_b))
                val_loss += float(loss_fn(pred, y_b).item()) * s_b.size(0)

        train_loss /= len(train_ds)
        val_loss /= len(val_ds)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "val_loss": best_val,
            "num_pairs": num_pairs,
        },
        out_path,
    )
    print(f"Saved trained weights to {out_path} (best val_loss={best_val:.5f})")
    return {"weights_path": str(out_path), "best_val_loss": best_val}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train OpenGrade local ColorMatchNet model.")
    parser.add_argument("--pairs", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--samples-dir", type=Path, default=None)
    args = parser.parse_args()
    train_model(num_pairs=args.pairs, epochs=args.epochs, out_path=args.out, samples_dir=args.samples_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
