# MNIST Lab · FCN vs CNN

I revisited an undergraduate assignment from my Artificial Neural Networks and Machine Learning course. The task was to train two classifiers on the same handwritten digits. This version was rebuilt from my notes with AI assistance. The numbers below come from the new run.

## Which digits still caused trouble?

Both models most often mistook a **4 for a 9**. The fully connected network made that mistake 109 times. The CNN made it 32 times. An 8 read as a 3 was also common (66 vs 27). To find out whether a closed top on a handwritten 4 explains the confusion, I would need to inspect those particular images.

[FCN confusion matrix](report/FCN.csv) · [CNN confusion matrix](report/CNN.csv)

Rows are true digits 0–9, columns are predictions 0–9. I checked the saved weights independently with NumPy on the same test images. To inspect a new run in PyTorch, use `python evaluate.py results/full/<run-folder>` with the actual folder path.

## Results on 10,000 held-out MNIST digits

| Model | Trainable parameters | Test accuracy |
| --- | ---: | ---: |
| Fully connected | 94,160 | 89.59% |
| Convolutional | 23,902 | 96.12% |

In this five-epoch CPU run, the CNN gained 6.53 percentage points with 74.62% fewer parameters. Both models trained on 60,000 examples. This is a single-seed comparison, not an estimate across repeated trials.

![Sampled training loss and predictions for the first test digit 8](report/comparison.png)

[Recorded metrics and run settings](report/metrics.json)

## Run

- Google Colab: upload MNIST.ipynb to https://colab.research.google.com/ and run all cells in order. The notebook includes both source files and an optional results download.
- macOS with uv: run `zsh run.command --quick` for 2,048 training and 512 test samples (one epoch), then `zsh run.command` for all 60,000 training and 10,000 test samples. Both modes download MNIST on first use. CPU by default. Optional: `zsh run.command --device mps --epochs 5`.
- Other Python environments: install requirements.txt and run `python train.py`. Use Python 3.13 if available.

## Experiment

FCN uses 784 → 100 → 100 → 50 → 10. CNN uses valid convolutions and two 2×2 max pools. Spatial sizes progress through 28 → 24 → 12 → 8 → 4 → 2. Head: 128 → 120 → 10. ReLU follows hidden layers. Both use SGD at 0.01 and cross-entropy on raw logits. Softmax is applied only to display probabilities.

Batch size 64, seed 42, five epochs, pool placement and the first test-set 8 are reconstruction choices. Each model uses the same training shuffle sequence. No test-time tuning. Compare test accuracy, parameter count and errors, not a single prediction. The chart samples individual batch losses, so fluctuations are expected.

Each run saves FCN.pt, CNN.pt, metrics.json and comparison.png under results/. Use fcn() or cnn() from architecture.py to load the corresponding state dictionary.

## Offline check

Run `python smoke.py` with NumPy. This separate implementation keeps a separate copy of the layer specifications and manually computes gradients on ten fixed synthetic seven-segment digits. smoke.log records this check only. It verifies small-sample fitting, not PyTorch execution or MNIST generalisation.
