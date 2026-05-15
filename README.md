# Cube Bottleneck Method

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

> **Compression as an Analytical Instrument: Detecting Sample Difficulty through Cube-Shaped Bottlenecks**
>
> Ivelin Likov · 2026

Reference implementation of the cube bottleneck method. A 4 × 4 × 4 spatial bottleneck inserted between a convolutional encoder and a classifier head is shown to organise its representations by **sample difficulty**, not class identity. PCA on the bottleneck recovers a per-sample difficulty axis, and the method is validated across five datasets spanning image classification (MNIST, CIFAR-10, CIFAR-100) and intrusion detection (CICIDS2017, UNSW-NB15).

---

## What this repository contains

```
cube-bottleneck/                  # repo root: 3d-cube-bottleneck on GitHub
├── src/
│   ├── models.py              # CubeBottleneckNet & FlatBaselineNet
│   └── analysis.py            # PCA + Pearson r + Cohen's d + Fisher ratio
├── scripts/
│   ├── minimal_example.py     # 5-epoch MNIST demo of the full pipeline
│   ├── multi_dataset.py       # full 5-dataset experiment from the paper
│   ├── cube_experiment_v3.py  # CICIDS2017 V3 (mid-training, strong signal)
│   └── cube_experiment_v4.py  # CICIDS2017 V4 (over-trained, signal collapse)
├── docs/                      # method diagrams
├── requirements.txt
├── LICENSE                    # MIT
├── CITATION.cff
└── README.md
```

---

## Quick start

```bash
git clone https://github.com/Ivelin2022/3d-cube-bottleneck.git
cd 3d-cube-bottleneck
pip install -r requirements.txt

# 5-epoch MNIST demo (~5 minutes on a laptop GPU)
python scripts/minimal_example.py
```

The minimal example trains a `CubeBottleneckNet` on MNIST and prints the per-PC analysis table:

```
PC    Pearson r     Cohen d       Fisher F      Var %
------------------------------------------------------------
1     -0.0123       +0.4521       1.4823        45.32
2     +0.0089       -0.1108       0.8765        18.94
...
```

For the full reproduction of the paper, run `scripts/multi_dataset.py` (requires the cybersecurity datasets to be downloaded; see *Data* below).

---

## Using the method on your own data

```python
import torch, numpy as np
from src import CubeBottleneckNet, analyse_bottleneck

# 1. train your model
model = CubeBottleneckNet(num_classes=10, cube_size=4, in_channels=3)
# ... your training loop ...

# 2. collect bottleneck + logits on the test set
model.eval()
bottleneck, logits, labels = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        z = model(x)
        bottleneck.append(model.get_bottleneck().cpu().numpy())
        logits.append(z.cpu())
        labels.append(y.numpy())

bottleneck = np.concatenate(bottleneck)
logits     = torch.cat(logits)
labels     = np.concatenate(labels)

# 3. run the analysis
results = analyse_bottleneck(bottleneck, logits, labels, n_components=5)
for r in results:
    print(f"PC{r.pc}: r={r.pearson_r:+.3f}  d={r.cohen_d:+.3f}  F={r.fisher_F:.3f}")
```

---

## Method, in one paragraph

For each test sample $i$, define a continuous difficulty score $d_i = 1 - \max_c\,\mathrm{softmax}(\mathrm{logits}_i)_c$. Run PCA on the 64-dimensional bottleneck activations to obtain principal components $\mathrm{PC}_1, \dots, \mathrm{PC}_5$. For each PC, compute three statistics: Pearson $r$ between the PC score and difficulty (the linear association), Cohen's $d$ between correctly and incorrectly classified samples (the effect size), and the Fisher ratio across class labels (between-class variance / within-class variance). The empirical finding is that Fisher ratios fall **below unity** on every PC for four of the five datasets — meaning the bottleneck is organised by difficulty, not by class.

---

## Key findings reproduced by this code

1. **PCs encode difficulty, not class.** Fisher ratios < 1 on PC1–PC5 for CIFAR-10, CIFAR-100, CICIDS2017, and UNSW-NB15. MNIST is the exception (it is too easy to produce a difficulty spectrum).
2. **Domain-dependent PC positioning.** On image data the difficulty signal sits on early PCs (PC1, PC2). On tabular cybersecurity data it sits on later PCs (PC4, PC5).
3. **Training regime governs signal preservation.** Over-trained models drive mean difficulty toward zero and collapse Pearson $r$. Cohen's $d$ remains informative under those conditions (see `cube_experiment_v3.py` vs. `cube_experiment_v4.py`).

---

## Data

Image datasets (MNIST, CIFAR-10, CIFAR-100) are downloaded automatically by `torchvision`. The cybersecurity datasets must be obtained separately:

| Dataset    | Source                                                             |
|------------|--------------------------------------------------------------------|
| CICIDS2017 | <https://www.unb.ca/cic/datasets/ids-2017.html>                    |
| UNSW-NB15  | <https://research.unsw.edu.au/projects/unsw-nb15-dataset>          |

Place CSVs under `./cicids2017_data/` and `./unsw_nb15_data/` respectively.

---

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- See `requirements.txt` for the full list

A consumer GPU (e.g. RTX 4090) is sufficient for full reproduction; CPU works for the minimal example.

---

## Citation

```bibtex
@misc{likov2026compression,
  author       = {Ivelin Likov},
  title        = {Compression as an Analytical Instrument: Detecting Sample Difficulty through Cube-Shaped Bottlenecks},
  year         = {2026},
  howpublished = {Preprint},
}
```

---

## Acknowledgements

Anthropic's Claude (Claude Opus 4.7) was used as a writing and analysis assistant during the preparation of the accompanying manuscript. All experimental design, code implementation, results, and scientific claims are the author's own.

---

## License

MIT. See [LICENSE](LICENSE).
