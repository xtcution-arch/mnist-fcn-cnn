# Handwritten digit recognition with PyTorch

For my undergraduate course in Artificial Neural Networks and Machine Learning, I worked on two MNIST assignments. One used a fully connected network (FCN) and the other used a convolutional network (CNN). I revisited both using my course notes to see how they compared after five epochs.

## The two models

The FCN flattens each 28 × 28 image into 784 values. Its first layer alone has 78,500 parameters, including the biases. That's more than three times the size of the entire CNN.

The CNN starts with six 5 × 5 filters. Each filter uses the same weights at different positions in the image. After three convolutions and two max-pooling steps, the network has 32 feature maps of size 2 × 2. That's where the 128 inputs to the first fully connected layer come from.

Both models are in [architecture.py](architecture.py).

## Results

I trained both models on the same 60,000 images using SGD, a learning rate of 0.01, a batch size of 64 and cross-entropy loss. These results are from one run with seed 42.

| Model | Parameters | Correct out of 10,000 | Test accuracy |
| --- | ---: | ---: | ---: |
| FCN | 94,160 | 8,959 | 89.59% |
| CNN | 23,902 | 9,612 | 96.12% |

![Training loss and predictions for a handwritten 8](report/comparison.png)

Both models got the example 8 right. I was more curious about which mistakes they had in common. The most frequent one for both was reading a 4 as a 9. The FCN did this 109 times and the CNN did it 32 times. I'd like to look at those 32 images next to see how many of the 4s have a closed top.

[FCN confusion matrix](report/FCN.csv) · [CNN confusion matrix](report/CNN.csv) · [Training log](report/metrics.json)

In each matrix, rows are the true digits and columns are the predictions, both in order from 0 to 9.

## Running the experiment

Open [MNIST.ipynb](MNIST.ipynb) in Google Colab, or run these commands in a Python environment from the project folder.

```bash
python -m pip install -r requirements.txt
python train.py
```

The first run downloads MNIST. For a shorter test, use `python train.py --quick`. On macOS with uv installed, `zsh run.command` handles setup and training.

To check the mistakes, run `python evaluate.py results/full/<run-folder>` with the folder printed at the end of training.
