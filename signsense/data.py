"""Read the official GTSRB archives into small arrays.

Run once:  python -m signsense.data

Images are read straight from the zip files, resized, and saved as .npy files
that training memory-maps, so the full dataset never has to fit in RAM.
"""

import argparse
import csv
import io
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path("data")
SIZE = 48
ARCHIVE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html"
FILES = {
    "train": "GTSRB-Training_fixed.zip",
    "test": "GTSRB_Final_Test_Images.zip",
    "answers": "GTSRB_Final_Test_GT.zip",
}
_TRAIN_NAME = re.compile(r"/(\d{5})/(\d{5})_\d{5}\.ppm$")


def to_array(image: Image.Image) -> np.ndarray:
    """The one resize used everywhere, so the web app sees what the model trained on."""
    return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


def _read(archive: zipfile.ZipFile, names: list[str]) -> np.ndarray:
    images = np.empty((len(names), SIZE, SIZE, 3), dtype=np.uint8)
    for i, name in enumerate(names):
        with archive.open(name) as file:
            images[i] = to_array(Image.open(file))
    return images


def prepare(folder: Path = DATA) -> None:
    missing = [name for name in FILES.values() if not (folder / name).exists()]
    if missing:
        raise SystemExit(f"Download {', '.join(missing)} from\n{ARCHIVE}\ninto {folder.resolve()}")

    with zipfile.ZipFile(folder / FILES["train"]) as archive:
        found = sorted((m[1], m[2], m.string) for name in archive.namelist() if (m := _TRAIN_NAME.search(name)))
        np.save(folder / "train_images.npy", _read(archive, [name for _, _, name in found]))
        np.save(folder / "train_labels.npy", np.array([int(label) for label, _, _ in found]))
        # One track is about 30 photos of the same physical sign.
        np.save(folder / "train_tracks.npy", np.array([int(track) for _, track, _ in found]))

    with zipfile.ZipFile(folder / FILES["answers"]) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        rows = list(csv.DictReader(io.StringIO(archive.read(name).decode()), delimiter=";"))
    answers = {row["Filename"]: int(row["ClassId"]) for row in rows}
    with zipfile.ZipFile(folder / FILES["test"]) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".ppm"))
        np.save(folder / "test_images.npy", _read(archive, names))
        np.save(folder / "test_labels.npy", np.array([answers[n.rsplit("/", 1)[-1]] for n in names]))


def load(split: str, folder: Path = DATA) -> tuple[np.ndarray, np.ndarray]:
    path = folder / f"{split}_images.npy"
    if not path.exists():
        raise SystemExit("The dataset is not prepared yet. Run: python -m signsense.data")
    return np.load(path, mmap_mode="r"), np.load(folder / f"{split}_labels.npy")


def split_by_track(
    labels: Iterable[int], tracks: Iterable[int], fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole signs for validation, at least one per class.

    A random split would put near-identical photos of one sign on both sides,
    and validation accuracy would look far better than it is.
    """
    labels, tracks = np.asarray(labels), np.asarray(tracks)
    rng = np.random.default_rng(seed)
    held_out = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        own = np.unique(tracks[labels == label])
        chosen = rng.permutation(own)[: max(1, round(len(own) * fraction))]
        held_out |= (labels == label) & np.isin(tracks, chosen)
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    prepare()
    for part in ("train", "test"):
        images, labels = load(part)
        print(f"{part}: {len(images)} images, {len(np.unique(labels))} classes")
