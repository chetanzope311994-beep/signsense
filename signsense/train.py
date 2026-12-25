"""Train a model.

    python -m signsense.train --name robust
    python -m signsense.train --name plain --plain

Only training and validation images are used here. The test set is opened by
signsense.evaluate alone.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from signsense.data import DATA, load, split_by_track
from signsense.model import SignNet
from signsense.transforms import CONDITIONS, augment, shift_and_turn

MODELS = Path("models")
TARGET_PRECISION = 0.99


def to_batch(images: np.ndarray) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def scores(model: SignNet, images: np.ndarray, change=None, batch: int = 256) -> Tensor:
    model.eval()
    parts = []
    for start in range(0, len(images), batch):
        x = to_batch(images[start : start + batch])
        parts.append(model(change(x) if change else x))
    return torch.cat(parts)


def macro_recall(predicted: Tensor, labels: Tensor) -> float:
    """Average accuracy per class, so rare signs count as much as common ones."""
    return float(torch.stack([(predicted[labels == c] == c).float().mean() for c in labels.unique()]).mean())


def fit_temperature(logits: Tensor, labels: Tensor) -> float:
    """One number that makes confidence match how often the model is right."""
    log_t = torch.zeros(1, requires_grad=True)
    optimiser = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def closure():
        optimiser.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimiser.step(closure)
    return float(log_t.exp())


def pick_threshold(confidence: Tensor, correct: Tensor, target: float = TARGET_PRECISION) -> float:
    """Lowest confidence at which accepted answers are still right ``target`` of the time."""
    confidence, order = confidence.sort(descending=True)
    precision = correct[order].double().cumsum(0) / torch.arange(1, len(order) + 1)
    # Equal confidences are accepted together, so only the last of a tie counts.
    ends = torch.cat([confidence[1:] != confidence[:-1], torch.tensor([True])])
    good = torch.nonzero((precision >= target) & ends)
    return float(confidence[good[-1]]) if len(good) else 1.0


def calibrate(model: SignNet, images: np.ndarray, labels: Tensor) -> tuple[float, float]:
    """Set confidence on clean and degraded validation images together.

    On clean images alone the model is nearly always right, so it would never
    learn when to say "not sure".
    """
    g = torch.Generator().manual_seed(1)
    logits = [scores(model, images)]
    for change in CONDITIONS.values():
        for severity in (0.4, 0.8):
            logits.append(scores(model, images, lambda x, c=change, s=severity: c(x, s, g)))
    pooled, repeated = torch.cat(logits), labels.repeat(len(logits))
    temperature = fit_temperature(pooled, repeated)
    confidence, predicted = (pooled / temperature).softmax(1).max(1)
    return temperature, pick_threshold(confidence, predicted == repeated)


def train(name: str, epochs: int, plain: bool, seed: int, batch: int = 128, limit: int | None = None) -> dict:
    torch.manual_seed(seed)
    images, label_array = load("train")
    tracks = np.load(DATA / "train_tracks.npy")
    train_ids, val_ids = split_by_track(label_array, tracks)
    if limit:
        train_ids = np.random.default_rng(seed).permutation(train_ids)[:limit]
    labels = torch.from_numpy(label_array).long()
    val_images, val_labels = np.asarray(images[val_ids]), labels[val_ids]

    model = SignNet()
    size = sum(p.numel() for p in model.parameters())
    print(f"{name}: {len(train_ids)} training and {len(val_ids)} validation images, {size:,} parameters", flush=True)
    optimiser = torch.optim.AdamW(model.parameters(), weight_decay=0.02)
    steps = len(train_ids) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 4e-3, total_steps=steps * epochs, pct_start=0.2)
    change = shift_and_turn if plain else augment

    history, best = [], -1.0
    MODELS.mkdir(exist_ok=True)
    for epoch in range(1, epochs + 1):
        started, total = time.perf_counter(), 0.0
        model.train()
        order = train_ids[torch.randperm(len(train_ids)).numpy()]
        for step in range(steps):
            ids = np.sort(order[step * batch : (step + 1) * batch])
            loss = F.cross_entropy(model(change(to_batch(images[ids]))), labels[ids], label_smoothing=0.05)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
        predicted = scores(model, val_images).argmax(1)
        row = {
            "epoch": epoch,
            "loss": round(total / steps, 4),
            "val_accuracy": round(float((predicted == val_labels).float().mean()), 4),
            "val_macro_recall": round(macro_recall(predicted, val_labels), 4),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["val_macro_recall"] > best:
            best = row["val_macro_recall"]
            torch.save(model.state_dict(), MODELS / f"{name}.pt")

    model.load_state_dict(torch.load(MODELS / f"{name}.pt", weights_only=True))
    temperature, threshold = calibrate(model, val_images, val_labels)
    info = {
        "name": name,
        "augmentation": "geometry only" if plain else "geometry, lighting, noise, grey patches",
        "seed": seed,
        "parameters": size,
        "temperature": round(temperature, 4),
        "threshold": round(threshold, 4),
        "history": history,
    }
    (MODELS / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"temperature {temperature:.3f}, not-sure threshold {threshold:.3f}", flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--plain", action="store_true", help="only small shifts and turns, for comparison")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use fewer training images, for a quick trial")
    args = parser.parse_args()
    train(args.name, args.epochs, args.plain, args.seed, limit=args.limit)
