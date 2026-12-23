"""Check saved weights against every MNIST test image."""
from pathlib import Path
import sys
import torch
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from architecture import fcn, cnn


@torch.no_grad()
def evaluate(folder):
    test = MNIST('data', train=False, download=True, transform=ToTensor())
    for name, build in [('FCN', fcn), ('CNN', cnn)]:
        model = build()
        model.load_state_dict(torch.load(folder / (name+'.pt'), map_location='cpu', weights_only=True))
        model.eval()
        matrix = torch.zeros(10, 10, dtype=torch.long)
        for x, y in DataLoader(test, batch_size=256):
            pred = model(x).argmax(1)
            matrix += torch.bincount(y*10 + pred, minlength=100).reshape(10,10)
        print(name, 'rows = actual, columns = predicted')
        print(matrix)
        print('Correct:', matrix.trace().item(), '/', len(test))
        matrix.fill_diagonal_(0)
        for index in matrix.flatten().topk(3).indices.tolist():
            i, j = divmod(index, 10)
            print(f'{i} -> {j}: {matrix[i,j].item()}')


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
