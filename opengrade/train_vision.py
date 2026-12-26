"""Train VisionGradeNet (MobileNetV3-Small backbone + OKLab features) on paired grades."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from opengrade.dataset import _sample_cinematic_grade, load_base_scenes
from opengrade.neural_model import FEATURE_DIM, PARAM_DIM, apply_neural_params_to_rgb, extract_color_features
from opengrade.train import _decode_raw_torch
from opengrade.vision_model import VISION_WEIGHTS_PATH, _prep_vision_tensor, build_vision_model


def train_vision_model(
    num_pairs: int = 4000,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    out_path: Path = VISION_WEIGHTS_PATH,
    samples_dir: Path | None = None,
) -> dict:
    """Precompute MobileNetV3 embeddings on base/graded scenes and train VisionGradeNet head."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_vision_model(pretrained_backbone=True).to(device)
    model.eval()

    scenes = load_base_scenes(samples_dir=samples_dir, num_synthetic=200, seed=42)
    n_scenes = len(scenes)

    # Pre-extract visual+color embeddings for ungraded scenes (fast!)
    src_v_list, src_f_list = [], []
    with torch.no_grad():
        for sc in scenes:
            img_t = _prep_vision_tensor(sc).unsqueeze(0).to(device)
            v = model.pool(model.features(img_t)).flatten(1).cpu()[0]
            src_v_list.append(v)
            src_f_list.append(torch.from_numpy(extract_color_features(sc, max_samples=4096)))

    e_dim = 576 + FEATURE_DIM
    e_src_all = torch.empty((num_pairs, e_dim), dtype=torch.float32)
    e_ref_all = torch.empty((num_pairs, e_dim), dtype=torch.float32)
    targets_all = torch.empty((num_pairs, PARAM_DIM), dtype=torch.float32)

    with torch.no_grad():
        for i in range(num_pairs):
            idx_s = int(rng.integers(0, n_scenes))
            idx_r = idx_s if (rng.random() < 0.5) else int(rng.integers(0, n_scenes))

            if rng.random() < 0.35:
                sc_s = np.clip(0.5 + (scenes[idx_s] - 0.5) * rng.uniform(0.55, 0.85), 0.0, 1.0)
                v_s = model.pool(model.features(_prep_vision_tensor(sc_s).unsqueeze(0).to(device))).flatten(1).cpu()[0]
                f_s = torch.from_numpy(extract_color_features(sc_s, max_samples=4096))
                e_src_all[i] = torch.cat([v_s, f_s], dim=0)
            else:
                e_src_all[i] = torch.cat([src_v_list[idx_s], src_f_list[idx_s]], dim=0)

            gt = _sample_cinematic_grade(rng)
            graded_ref = apply_neural_params_to_rgb(scenes[idx_r], gt)
            v_r = model.pool(model.features(_prep_vision_tensor(graded_ref).unsqueeze(0).to(device))).flatten(1).cpu()[0]
            f_r = torch.from_numpy(extract_color_features(graded_ref, max_samples=4096))
            e_ref_all[i] = torch.cat([v_r, f_r], dim=0)
            targets_all[i] = torch.from_numpy(gt)

    split = int(0.9 * num_pairs)
    train_loader = DataLoader(
        TensorDataset(e_src_all[:split], e_ref_all[:split], targets_all[:split]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(e_src_all[split:], e_ref_all[split:], targets_all[split:]),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    best_val = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.head.train()
        tr_loss = 0.0
        for es, er, y in train_loader:
            es, er, y = es.to(device), er.to(device), y.to(device)
            optimizer.zero_grad()
            pred = _decode_raw_torch(model.head(torch.cat([es, er], dim=-1)))
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * es.size(0)
        scheduler.step()

        model.head.eval()
        va_loss = 0.0
        with torch.no_grad():
            for es, er, y in val_loader:
                es, er, y = es.to(device), er.to(device), y.to(device)
                pred = _decode_raw_torch(model.head(torch.cat([es, er], dim=-1)))
                va_loss += float(loss_fn(pred, y).item()) * es.size(0)

        tr_loss /= split
        va_loss /= (num_pairs - split)
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={tr_loss:.5f} | val_loss={va_loss:.5f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "val_loss": best_val, "num_pairs": num_pairs}, out_path)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.head.parameters())
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved {out_path} ({size_mb:.2f} MB) | total_params={total_params:,} | head_params={trainable_params:,} | best_val={best_val:.5f}")
    return {"weights_path": str(out_path), "best_val_loss": best_val, "total_params": total_params}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_vision_model(num_pairs=args.pairs, epochs=args.epochs)
