# Test results

Measured on the 12,630 images of the official GTSRB test set.

## Clean images

| Model | Accuracy | 95% interval | Average per class | Answered | Right when sure |
|---|---|---|---|---|---|
| robust | 98.26% | 98.02% to 98.49% | 97.87% | 87.9% | 100.0% |
| plain | 97.94% | 97.70% to 98.19% | 96.96% | 92.6% | 99.9% |

## Simulated road conditions

Accuracy by severity. Conditions marked * resemble changes the robust model saw in training.

| Condition | Model | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| fog | robust | 97.6% | 94.6% | 84.8% | 62.9% |
| fog | plain | 97.3% | 93.4% | 82.4% | 57.2% |
| motion blur | robust | 96.0% | 76.1% | 61.4% | 47.9% |
| motion blur | plain | 96.0% | 82.1% | 67.6% | 54.2% |
| low resolution | robust | 97.5% | 96.9% | 94.8% | 66.6% |
| low resolution | plain | 97.5% | 97.2% | 95.5% | 72.1% |
| darkness * | robust | 98.3% | 97.8% | 95.1% | 57.9% |
| darkness * | plain | 97.8% | 96.9% | 89.4% | 33.9% |
| stickers * | robust | 94.1% | 82.9% | 66.3% | 47.6% |
| stickers * | plain | 88.5% | 70.5% | 48.3% | 29.6% |

## Saying "not sure" (robust model)

Share of images answered, and accuracy on those answers.

| Condition | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| fog | 86.2%, 99.9% right | 78.7%, 99.8% right | 63.6%, 99.6% right | 37.7%, 99.0% right |
| motion blur | 79.3%, 99.9% right | 42.5%, 97.6% right | 36.4%, 91.1% right | 29.1%, 76.7% right |
| low resolution | 85.6%, 99.9% right | 84.3%, 99.9% right | 77.3%, 99.8% right | 31.7%, 97.2% right |
| darkness | 87.8%, 100.0% right | 86.9%, 100.0% right | 79.9%, 99.8% right | 27.7%, 98.7% right |
| stickers | 73.4%, 99.7% right | 43.7%, 99.6% right | 19.7%, 99.3% right | 7.3%, 97.9% right |

## Most common mistakes (robust model, clean images)

| Sign | Mistaken for | Times |
|---|---|---|
| Right of way at next junction | Beware of ice or snow | 23 |
| Double curve | Wild animals crossing | 23 |
| Speed limit 70 | Speed limit 30 | 12 |
| Speed limit 60 | Speed limit 80 | 12 |
| General caution | Pedestrians | 11 |
