"""Measure trained models on the official test set.

    python -m signsense.evaluate robust plain

Writes reports/results.json and reports/results.md.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from signsense.data import load
from signsense.labels import LABELS
from signsense.model import SignNet
from signsense.train import MODELS, macro_recall, scores
from signsense.transforms import CONDITIONS, SEEN_IN_TRAINING

REPORTS = Path("reports")
SEVERITIES = (0.25, 0.5, 0.75, 1.0)


def load_model(name: str, folder: Path = MODELS) -> tuple[SignNet, dict]:
    model = SignNet()
    model.load_state_dict(torch.load(folder / f"{name}.pt", weights_only=True))
    return model.eval(), json.loads((folder / f"{name}.json").read_text())


def interval(correct: Tensor, rounds: int = 1000) -> list[float]:
    """95% bootstrap interval for accuracy."""
    n, p = len(correct), float(correct.float().mean())
    draws = torch.distributions.Binomial(n, torch.tensor(p)).sample((rounds,)) / n
    return [round(float(q), 4) for q in draws.quantile(torch.tensor([0.025, 0.975]))]


def summarise(logits: Tensor, labels: Tensor, info: dict) -> dict:
    confidence, predicted = (logits / info["temperature"]).softmax(1).max(1)
    correct, sure = predicted == labels, confidence >= info["threshold"]
    return {
        "accuracy": round(float(correct.float().mean()), 4),
        "answered": round(float(sure.float().mean()), 4),
        "accuracy_when_sure": round(float(correct[sure].float().mean()), 4) if sure.any() else None,
    }


def evaluate(name: str) -> dict:
    model, info = load_model(name)
    images, label_array = load("test")
    labels = torch.from_numpy(label_array).long()
    logits = scores(model, images)
    predicted = logits.argmax(1)

    clean = summarise(logits, labels, info)
    clean["interval"] = interval(predicted == labels)
    clean["macro_recall"] = round(macro_recall(predicted, labels), 4)

    wrong = predicted != labels
    pairs, counts = torch.stack([labels[wrong], predicted[wrong]], 1).unique(dim=0, return_counts=True)
    top = counts.argsort(descending=True)[:5].tolist()
    confusions = [
        {"sign": LABELS[pairs[i, 0]], "mistaken_for": LABELS[pairs[i, 1]], "times": int(counts[i])} for i in top
    ]

    conditions = {}
    for condition, change in CONDITIONS.items():
        conditions[condition] = {}
        for severity in SEVERITIES:
            g = torch.Generator().manual_seed(2)
            result = scores(model, images, lambda x, c=change, s=severity, g=g: c(x, s, g))
            conditions[condition][str(severity)] = summarise(result, labels, info)
        print(name, condition, [r["accuracy"] for r in conditions[condition].values()], flush=True)
    return {"clean": clean, "confusions": confusions, "conditions": conditions}


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def to_markdown(results: dict[str, dict]) -> str:
    names = list(results)
    lines = [
        "# Test results",
        "",
        "Measured on the 12,630 images of the official GTSRB test set.",
        "",
        "## Clean images",
        "",
        "| Model | Accuracy | 95% interval | Average per class | Answered | Right when sure |",
        "|---|---|---|---|---|---|",
    ]
    for name, result in results.items():
        c = result["clean"]
        lines.append(
            f"| {name} | {c['accuracy']:.2%} | {c['interval'][0]:.2%} to {c['interval'][1]:.2%} "
            f"| {c['macro_recall']:.2%} | {percent(c['answered'])} | {percent(c['accuracy_when_sure'])} |"
        )
    lines += [
        "",
        "## Simulated road conditions",
        "",
        "Accuracy by severity. Conditions marked * resemble changes the robust model saw in training.",
        "",
        "| Condition | Model | " + " | ".join(f"{s:.0%}" for s in SEVERITIES) + " |",
        "|---|---|" + "---|" * len(SEVERITIES),
    ]
    for condition in CONDITIONS:
        title = condition.replace("_", " ") + (" *" if condition in SEEN_IN_TRAINING else "")
        for name in names:
            row = results[name]["conditions"][condition]
            lines.append(f"| {title} | {name} | " + " | ".join(percent(r["accuracy"]) for r in row.values()) + " |")
    first = names[0]
    lines += [
        "",
        f'## Saying "not sure" ({first} model)',
        "",
        "Share of images answered, and accuracy on those answers.",
        "",
        "| Condition | " + " | ".join(f"{s:.0%}" for s in SEVERITIES) + " |",
        "|---|" + "---|" * len(SEVERITIES),
    ]
    for condition, row in results[first]["conditions"].items():
        cells = [f"{percent(r['answered'])}, {percent(r['accuracy_when_sure'])} right" for r in row.values()]
        lines.append(f"| {condition.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines += ["", f"## Most common mistakes ({first} model, clean images)", "", "| Sign | Mistaken for | Times |"]
    lines.append("|---|---|---|")
    lines += [f"| {c['sign']} | {c['mistaken_for']} | {c['times']} |" for c in results[first]["confusions"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+")
    found = {name: evaluate(name) for name in parser.parse_args().names}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(found, indent=2) + "\n")
    (REPORTS / "results.md").write_text(to_markdown(found))
    print(to_markdown(found))
