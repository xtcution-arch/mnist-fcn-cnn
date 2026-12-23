"""Reconstruction of the FCN/CNN MNIST coursework."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from architecture import MODELS


def build(name):
    layers = []
    channels, side = 1, 28
    for kind, *args in MODELS[name]:
        if kind == 'conv':
            out, k = args
            layers.append(nn.Conv2d(channels, out, k))
            channels, side = out, side-k+1
        elif kind == 'pool':
            layers.append(nn.MaxPool2d(2))
            side //= 2
        elif kind == 'flat':
            width = channels*side*side
            assert width == (784 if name == 'FCN' else 128)
            layers.append(nn.Flatten())
        elif kind == 'linear':
            layers.append(nn.Linear(width, args[0]))
            width = args[0]
        elif kind == 'relu':
            layers.append(nn.ReLU())
        else:
            raise ValueError(kind)
    return nn.Sequential(*layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--device', default='cpu', choices=['cpu','mps','cuda'])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    epochs = 1 if args.quick else args.epochs
    train, test = [datasets.MNIST('data', train=t, download=True,
                                  transform=transforms.ToTensor()) for t in (True, False)]
    if args.quick:
        train, test = Subset(train, range(2048)), Subset(test, range(512))
    sample = next(x for x, y in test if y == 8)
    folder = Path('results') / ('quick' if args.quick else 'full') / time.strftime('%Y%m%d-%H%M%S')
    folder.mkdir(parents=True)
    report = dict(train=len(train), test=len(test), epochs=epochs, seed=42,
                  batch_size=64, lr=0.01, device=args.device, torch=str(torch.__version__))
    fig, axes = plt.subplots(1, 2, figsize=(10,4))
    axes[1].imshow(sample.squeeze(), cmap='gray')
    axes[1].axis('off')
    captions = ['True label: 8']
    for name in MODELS:
        torch.manual_seed(42)
        batches = DataLoader(train, batch_size=64, shuffle=True,
                             generator=torch.Generator().manual_seed(42))
        model = build(name).to(args.device)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        steps, losses = [], []
        step = 0
        model.train()
        for epoch in range(epochs):
            for x, y in batches:
                opt.zero_grad()
                loss = criterion(model(x.to(args.device)), y.to(args.device))
                loss.backward()
                opt.step()
                step += 1
                if step == 1 or step % 100 == 0 or step == len(batches)*epochs:
                    steps.append(step)
                    losses.append(loss.item())
                    print(name, 'epoch', epoch+1, 'step', step, 'loss', losses[-1], flush=True)
        model.eval()
        with torch.no_grad():
            correct = sum((model(x.to(args.device)).argmax(1).cpu() == y).sum().item()
                          for x,y in DataLoader(test, batch_size=256))
            probs = model(sample[None].to(args.device)).softmax(1)[0]
            pred = probs.argmax().item()
        accuracy = correct / len(test)
        print(f'{name}: accuracy {accuracy:.2%}, example 8 predicted {pred}')
        report[name] = dict(accuracy=accuracy, parameters=sum(p.numel() for p in model.parameters()),
                            predicted_digit=pred, probabilities=probs.tolist(), steps=steps, losses=losses)
        torch.save(model.cpu().state_dict(), folder / (name+'.pt'))
        axes[0].plot(steps, losses, '.-', label=name)
        captions.append(f'{name}: {pred} (score {probs[pred].item():.1%})')
    axes[0].set(xlabel='Training step', ylabel='Batch cross-entropy')
    axes[0].legend()
    axes[1].set_title('\n'.join(captions))
    fig.tight_layout()
    fig.savefig(folder / 'comparison.png')
    (folder/'metrics.json').write_text(json.dumps(report, indent=2))
    print(folder.resolve())


if __name__ == '__main__':
    main()
