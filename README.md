# SignSense

[![CI](https://github.com/chetanzope311994-beep/signsense/actions/workflows/ci.yml/badge.svg)](https://github.com/chetanzope311994-beep/signsense/actions/workflows/ci.yml)

A small neural network that reads road signs, shows which part of the photo it used, and **says "not sure" instead of guessing**.

![A heavily blurred stop sign: the model answers "Not sure" and shows its best guess](docs/app.jpg)

This is a learning project. It is not for use in driving.

## Results

Measured on all 12,630 images of the official German Traffic Sign Recognition Benchmark (GTSRB) test set. The network has 178,627 parameters, trains in about 15 minutes on a laptop without a graphics card, and answers in about 10 ms.

| | Robust model | Plain model |
|---|---|---|
| Accuracy | **98.26%** (95% interval 98.02% to 98.49%) | 97.94% (97.70% to 98.19%) |
| Average accuracy per sign type | 97.87% | 96.96% |
| Images it answers instead of saying "not sure" | 87.9% | 92.6% |
| Accuracy on the images it answers | **99.97%** | 99.87% |

Both models use the same network. The plain one trained with small shifts and turns only. The robust one also trained with changes in light, noise and grey patches.

### Does robust training help?

Partly. Accuracy when each condition is simulated at 75% strength:

| Condition | Robust | Plain | Similar to robust training? |
|---|---|---|---|
| Stickers | **66.3%** | 48.3% | yes |
| Darkness | **95.1%** | 89.4% | yes |
| Fog | **84.8%** | 82.4% | no |
| Low resolution | 94.8% | **95.5%** | no |
| Motion blur | 61.4% | **67.6%** | no |

It helped most with the problems it had practised, gave a small gain in fog, and was **worse on motion blur**. Robustness to one problem did not carry over to the others.

"Not sure" helps, but it has limits too. In 75% fog the robust model answers 64% of images and gets 99.6% of those right. In the strongest motion blur it is right on only 77% of the images it still answers.

All severities and the most common mistakes are in [`reports/results.md`](reports/results.md).

## Try it

The trained models are included, so no dataset is needed. Python 3.11 or newer:

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS and Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn signsense.app:app
```

Open http://127.0.0.1:8000, choose a photo and drag a square around the sign. The API is documented at `/docs`.

Or with Docker: `docker build -t signsense . && docker run -p 8000:8000 signsense`

## Train it yourself

Download the three files listed in [`signsense/data.py`](signsense/data.py) from the [official GTSRB archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) into `data/`, then:

```bash
python -m signsense.data
python -m signsense.train --name robust
python -m signsense.train --name plain --plain
python -m signsense.evaluate robust plain
```

## Design choices

- **Validation is split by physical sign.** GTSRB has about 30 near-identical photos of each sign. Splitting photo by photo would put copies on both sides and make the score look better than it is.
- **The test set is opened only by `evaluate.py`.** Training, model selection and the "not sure" level use training and validation images.
- **The evidence map is exact.** The network averages a 6 by 6 grid of scores per sign, so the map shows the numbers that made the decision. It is not an estimate added afterwards.
- **Confidence is corrected with one number** (temperature scaling). "Not sure" starts at the lowest confidence where 99% of accepted validation answers were right.
- **Images are never mirrored in training.** That would turn "keep left" into "keep right".

## Limits

- The simulated conditions never appear in training, but they were applied to *validation* images when setting the "not sure" level. So that level was tuned with these kinds of damage in mind, and unfamiliar kinds may fool it more often.
- The conditions are simple simulations, not photos taken in real fog or darkness.
- Each model was trained once. Small gaps between them could change with another random seed.
- It knows 43 German sign types and always assumes the selection holds one. Given something else, it can still name a sign.
- It does not find signs in a street scene. You select the sign.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

## Data

J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel, "The German Traffic Sign Recognition Benchmark: A multi-class classification competition", IJCNN 2011. The dataset is not included in this repository.
