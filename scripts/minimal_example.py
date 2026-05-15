"""
Minimal example
===============

Trains a CubeBottleneckNet on MNIST for a few epochs and runs the full
per-PC analysis. Reproduces a small slice of the headline finding from
the paper: bottleneck PCs encode difficulty rather than class identity.

Usage:
    python scripts/minimal_example.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src import CubeBottleneckNet, analyse_bottleneck


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Data ---
    transform = transforms.Compose([transforms.ToTensor()])
    train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    # --- Model ---
    model = CubeBottleneckNet(num_classes=10, cube_size=4, in_channels=1).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    optimiser = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # --- Train (5 epochs is enough for a demo) ---
    for epoch in range(1, 6):
        model.train()
        total_loss, correct = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
        acc = 100 * correct / len(train_set)
        print(f"Epoch {epoch}  loss={total_loss / len(train_set):.4f}  acc={acc:.2f}%")

    # --- Collect bottleneck activations + logits on the test set ---
    model.eval()
    all_bottleneck, all_logits, all_labels = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            all_bottleneck.append(model.get_bottleneck().cpu().numpy())
            all_logits.append(logits.cpu())
            all_labels.append(y.numpy())

    bottleneck = np.concatenate(all_bottleneck, axis=0)
    logits = torch.cat(all_logits, dim=0)
    labels = np.concatenate(all_labels, axis=0)

    # --- Per-PC analysis (the core method) ---
    print("\nPer-PC analysis (test set)\n" + "-" * 60)
    print(f"{'PC':<5}{'Pearson r':<14}{'Cohen d':<14}{'Fisher F':<14}{'Var %':<10}")
    print("-" * 60)
    for r in analyse_bottleneck(bottleneck, logits, labels, n_components=5):
        print(f"{r.pc:<5}{r.pearson_r:<+14.4f}{r.cohen_d:<+14.4f}"
              f"{r.fisher_F:<14.4f}{100 * r.explained_variance_ratio:<10.2f}")

    print("\nNote: MNIST trains too cleanly for the difficulty signal to dominate.")
    print("See scripts/cube_experiment_v3.py and scripts/multi_dataset.py for the")
    print("full cybersecurity and CIFAR experiments.")


if __name__ == "__main__":
    main()
