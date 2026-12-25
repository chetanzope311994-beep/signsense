"""Web page and API. Run: uvicorn signsense.app:app"""

import base64
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from signsense.data import DATA, load, to_array
from signsense.evaluate import REPORTS, load_model
from signsense.labels import LABELS
from signsense.train import MODELS, to_batch
from signsense.transforms import CONDITIONS

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 8_000_000
MAX_PIXELS = 40_000_000
SAMPLES = 12

app = FastAPI(title="SignSense", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@lru_cache
def get_model():
    return load_model(os.getenv("SIGNSENSE_MODEL", "robust"), Path(os.getenv("SIGNSENSE_MODELS", MODELS)))


def open_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "This image is over 8 MB")
    try:
        # Only these decoders run, and the size is read before any pixels are.
        image = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP"))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "This image has too many pixels")
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(415, "Upload a JPEG, PNG or WebP image") from None


def png(pixels) -> bytes:
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG")
    return out.getvalue()


@app.post("/api/predict")
def predict(
    file: Annotated[UploadFile, File()],
    condition: Annotated[Literal["none", *CONDITIONS], Form()] = "none",
    severity: Annotated[float, Form(ge=0, le=1)] = 0.5,
):
    model, info = get_model()
    x = to_batch(to_array(open_image(file.file.read(MAX_BYTES + 1)))[None])
    if condition != "none":
        # A fixed seed keeps the picture still while the slider moves.
        x = CONDITIONS[condition](x, severity, torch.Generator().manual_seed(3))

    logits, evidence = model.explain(x)
    probabilities = (logits / info["temperature"]).softmax(1)[0]
    values, classes = probabilities.topk(3)
    # Compare with the average class, to show evidence for this sign in particular.
    heat = (evidence[0, classes[0]] - evidence[0].mean(0)).clamp_min(0)
    seen = (x[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()
    return {
        "sure": bool(values[0] >= info["threshold"]),
        "threshold": info["threshold"],
        "top": [{"label": LABELS[c], "probability": round(float(p), 4)} for p, c in zip(values, classes, strict=True)],
        "heat": (heat / heat.max().clamp_min(1e-6)).tolist(),
        "seen": "data:image/png;base64," + base64.b64encode(png(seen)).decode(),
    }


@lru_cache
def sample_ids() -> tuple[int, ...]:
    """Test images spread over different signs. Empty when the dataset is not here."""
    if not (DATA / "test_images.npy").exists():
        return ()
    _, labels = load("test")
    first = {}
    for i, label in enumerate(labels.tolist()):
        first.setdefault(label, i)
    wanted = (14, 1, 12, 13, 17, 25, 11, 38, 33, 18, 22, 40)
    return tuple(first[c] for c in wanted[:SAMPLES])


@app.get("/api/info")
def info() -> dict:
    results = REPORTS / "results.json"
    name = get_model()[1]["name"]
    measured = json.loads(results.read_text()).get(name, {}).get("clean") if results.exists() else None
    return {"samples": len(sample_ids()), "conditions": list(CONDITIONS), "test": measured}


@app.get("/api/samples/{index}.png")
def sample(index: int) -> Response:
    if not 0 <= index < len(sample_ids()):
        raise HTTPException(404, "No such sample")
    images, _ = load("test")
    return Response(png(images[sample_ids()[index]]), media_type="image/png")


@app.get("/health", include_in_schema=False)
def health() -> dict[str, str]:
    get_model()
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
