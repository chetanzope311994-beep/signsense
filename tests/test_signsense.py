import io
import json
import zipfile

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from signsense import app as web
from signsense import data
from signsense.labels import LABELS
from signsense.model import CLASSES, SignNet
from signsense.train import fit_temperature, macro_recall, pick_threshold
from signsense.transforms import CONDITIONS, augment


def image_bytes(size=(60, 50), kind="PNG", colour=(200, 30, 30)):
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, kind)
    return out.getvalue()


# --- data ---------------------------------------------------------------------


def test_split_never_shares_a_sign():
    # Track numbers restart for every class, as they do in GTSRB.
    labels = np.repeat([0, 0, 0, 0, 0, 1, 1], 30)
    tracks = np.repeat([0, 1, 2, 3, 4, 0, 1], 30)
    train, val = data.split_by_track(labels, tracks)
    signs = lambda ids: set(zip(labels[ids].tolist(), tracks[ids].tolist(), strict=True))  # noqa: E731
    assert not signs(train) & signs(val)
    assert set(labels[train]) == set(labels[val]) == {0, 1}
    assert sorted([*train, *val]) == list(range(len(labels)))


def test_prepare_matches_images_to_answers(tmp_path):
    with zipfile.ZipFile(tmp_path / data.FILES["train"], "w") as z:
        z.writestr("GTSRB/Training/00003/00007_00001.ppm", image_bytes(kind="PPM"))
        z.writestr("GTSRB/Training/00003/GT-00003.csv", "ignored")
    with zipfile.ZipFile(tmp_path / data.FILES["test"], "w") as z:
        z.writestr("GTSRB/Final_Test/Images/00001.ppm", image_bytes(kind="PPM", colour=(0, 0, 255)))
        z.writestr("GTSRB/Final_Test/Images/00000.ppm", image_bytes(kind="PPM"))
    with zipfile.ZipFile(tmp_path / data.FILES["answers"], "w") as z:
        z.writestr("GT-final_test.csv", "Filename;Width;ClassId\n00000.ppm;60;5\n00001.ppm;60;9\n")
    data.prepare(tmp_path)
    images, labels = data.load("test", tmp_path)
    assert labels.tolist() == [5, 9]
    assert images[1, 0, 0].tolist() == [0, 0, 255]
    assert np.load(tmp_path / "train_labels.npy").tolist() == [3]
    assert np.load(tmp_path / "train_tracks.npy").tolist() == [7]


# --- model --------------------------------------------------------------------


def test_heatmap_adds_up_to_the_score():
    torch.manual_seed(0)
    model = SignNet().eval()
    x = torch.rand(4, 3, 48, 48)
    logits, evidence = model.explain(x)
    assert evidence.shape == (4, CLASSES, 6, 6)
    assert torch.allclose(logits, model(x), atol=1e-4)


def test_flat_images_do_not_produce_nan():
    assert torch.isfinite(SignNet().eval()(torch.zeros(1, 3, 48, 48))).all()


def test_labels_cover_every_class():
    assert len(LABELS) == len(set(LABELS)) == CLASSES


# --- transforms ---------------------------------------------------------------


@pytest.mark.parametrize("name", CONDITIONS)
def test_conditions_stay_in_range_and_repeat(name):
    x = torch.rand(5, 3, 48, 48)
    change = CONDITIONS[name]
    assert torch.allclose(change(x, 0.0), x, atol=1e-5)
    results = [change(x, 1.0, torch.Generator().manual_seed(4)) for _ in range(2)]
    assert torch.equal(*results)
    assert results[0].shape == x.shape
    assert results[0].min() >= 0 and results[0].max() <= 1 + 1e-5
    assert (results[0] - x).abs().mean() > 0.02


def test_augmentation_never_mirrors():
    """Mirroring would turn "keep left" into "keep right" without changing the label."""
    x = torch.zeros(64, 3, 48, 48)
    x[..., 24:] = 1
    out = augment(x, torch.Generator().manual_seed(0))
    assert (out[..., 36:].mean((1, 2, 3)) > out[..., :12].mean((1, 2, 3))).float().mean() > 0.9
    assert out.min() >= 0 and out.max() <= 1


# --- confidence ---------------------------------------------------------------


def test_threshold_reaches_the_target_precision():
    confidence = torch.tensor([0.99, 0.95, 0.9, 0.6, 0.5])
    correct = torch.tensor([True, True, True, False, True])
    assert pick_threshold(confidence, correct, 0.99) == pytest.approx(0.9)
    assert pick_threshold(confidence, ~correct, 0.99) == 1.0


def test_threshold_does_not_split_ties():
    assert pick_threshold(torch.tensor([0.9, 0.9]), torch.tensor([True, False]), 0.99) == 1.0


def test_temperature_softens_an_overconfident_model():
    logits = torch.tensor([[8.0, 0.0]] * 10)
    labels = torch.tensor([0] * 7 + [1] * 3)
    softened = (logits / fit_temperature(logits, labels)).softmax(1)[0, 0]
    assert float(softened) == pytest.approx(0.7, abs=0.02)


def test_macro_recall_counts_classes_equally():
    labels = torch.tensor([0] * 9 + [1])
    assert macro_recall(torch.zeros(10, dtype=torch.long), labels) == pytest.approx(0.5)


# --- web ----------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, monkeypatch):
    torch.manual_seed(0)
    torch.save(SignNet().state_dict(), tmp_path / "robust.pt")
    (tmp_path / "robust.json").write_text(json.dumps({"name": "robust", "temperature": 1.0, "threshold": 0.9}))
    monkeypatch.setenv("SIGNSENSE_MODELS", str(tmp_path))
    monkeypatch.setattr(web, "DATA", tmp_path)
    web.get_model.cache_clear()
    web.sample_ids.cache_clear()
    yield TestClient(web.app)
    web.get_model.cache_clear()
    web.sample_ids.cache_clear()


@pytest.mark.parametrize("kind", ["PNG", "JPEG", "WEBP"])
def test_predict(client, kind):
    response = client.post(
        "/api/predict", files={"file": image_bytes(kind=kind)}, data={"condition": "fog", "severity": "0.4"}
    )
    body = response.json()
    assert response.status_code == 200, body
    assert body["sure"] is False  # an untrained model must not claim to know
    assert len(body["top"]) == 3 and len(body["heat"]) == 6
    assert body["seen"].startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    ("content", "status"),
    [(b"not an image", 415), (image_bytes()[:60], 415), (image_bytes(kind="GIF"), 415), (b"x" * 8_000_001, 413)],
)
def test_bad_uploads_are_refused(client, content, status):
    assert client.post("/api/predict", files={"file": content}).status_code == status


def test_huge_dimensions_are_refused(client):
    assert client.post("/api/predict", files={"file": image_bytes((7000, 6000))}).status_code == 413


def test_bad_options_are_refused(client):
    for options in ({"condition": "lava"}, {"condition": "fog", "severity": "2"}):
        assert client.post("/api/predict", files={"file": image_bytes()}, data=options).status_code == 422


def test_page_works_without_the_dataset(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/info").json()["samples"] == 0
    assert client.get("/api/samples/0.png").status_code == 404
