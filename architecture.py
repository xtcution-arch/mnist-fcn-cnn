from torch import nn


def fcn():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 100), nn.ReLU(),
        nn.Linear(100, 100), nn.ReLU(),
        nn.Linear(100, 50), nn.ReLU(),
        nn.Linear(50, 10),
    )


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 6, 5), nn.ReLU(),   # 28 -> 24
        nn.MaxPool2d(2),                 # 24 -> 12
        nn.Conv2d(6, 16, 5), nn.ReLU(),  # 12 -> 8
        nn.MaxPool2d(2),                 # 8 -> 4
        nn.Conv2d(16, 32, 3), nn.ReLU(), # 4 -> 2
        nn.Flatten(),
        nn.Linear(32 * 2 * 2, 120), nn.ReLU(),
        nn.Linear(120, 10),
    )
