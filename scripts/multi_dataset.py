#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   CUBE BOTTLENECK EXPERIMENT v4 - MULTI-DATASET (5 DATASETS)                ║
║                                                                              ║
║   Research Question:                                                         ║
║     Do principal components (PC1-PC5) of the compression bottleneck encode   ║
║     "difficulty" (continuous) rather than category, consistently across      ║
║     image classification AND intrusion detection datasets?                   ║
║                                                                              ║
║   v4 Enhancements over v3:                                                   ║
║     • Multi-dataset: MNIST, CIFAR-10, CIFAR-100, CICIDS2017, UNSW-NB15     ║
║     • Continuous difficulty: difficulty_i = 1 - max(softmax(logits_i))       ║
║     • Fisher ratio per PC for class separability measurement                ║
║     • Cross-dataset comparison visualisations                                ║
║     • Per-dataset subdirectories and grid dimensions                         ║
║     • Parameterised models (in_channels, input_features)                    ║
║                                                                              ║
║   Author: Ivelin Angelov                                                     ║
║   Institution: Birkbeck University of London                                 ║
║   Project: PhD Dissertation - Neural Network Compression as Analytical Tool  ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import json
import logging
import warnings
import urllib.request
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu, ks_2samp
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import torchvision
import torchvision.transforms as transforms

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, f1_score
)

warnings.filterwarnings('ignore')


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           CONFIGURATION                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass
class ExperimentConfig:
    """Central configuration for the experiment."""

    # PATHS
    data_dir: str = "./cicids2017_data"
    unsw_data_dir: str = "./unsw_nb15_data"
    mnist_data_dir: str = "./data"
    cifar_data_dir: str = "./data"
    output_dir: str = "./after_sending_the_idea_v1_results"

    # EXPERIMENT
    experiment_name: str = "CubeBottleneck_v4_MultiDataset"
    random_seed: int = 42
    datasets_to_run: Tuple[str, ...] = ("mnist", "cifar10", "cifar100", "cicids", "unsw_nb15")

    # DATA SPLITS
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # ARCHITECTURE
    cube_size: int = 4
    grid_height: int = 6
    grid_width: int = 13  # 6 * 13 = 78 (default for CICIDS)

    # PER-DATASET GRID DIMENSIONS (for tabular datasets reshaped to 2D)
    # Each entry: (height, width) such that h*w = number of features
    dataset_grids: Optional[Dict[str, Tuple[int, int]]] = None  # set in __post_init__

    # TRAINING
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    epochs: int = 25
    early_stopping_patience: int = 6
    dropout_rate: float = 0.3

    # MULTI-PC ANALYSIS
    num_pcs_to_analyse: int = 5  # Analyse PC1 through PC5
    pca_components: int = 10
    tsne_perplexity: int = 30
    min_samples_per_class: int = 50

    # LIVE VISUALISATION
    live_plot_interval: int = 1  # Save training plot every N epochs

    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        assert abs(total - 1.0) < 1e-6, f"Split ratios must sum to 1.0, got {total}"
        # Per-dataset grid dimensions for tabular data reshaped to 2D
        if self.dataset_grids is None:
            self.dataset_grids = {
                'cicids':    (6, 13),   # 6*13 = 78 features
                'unsw_nb15': (6, 7),    # 6*7  = 42 features
            }
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           LOGGING SYSTEM                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class ExperimentLogger:
    """Professional logging with console and file output."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.start_time = datetime.now()

        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(config.output_dir) / f"run_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Create per-dataset subdirectories
        self.dataset_dirs: Dict[str, Path] = {}
        for ds_name in config.datasets_to_run:
            ds_dir = self.run_dir / ds_name
            ds_dir.mkdir(parents=True, exist_ok=True)
            self.dataset_dirs[ds_name] = ds_dir
        cross_dir = self.run_dir / 'cross_dataset'
        cross_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_dirs['cross_dataset'] = cross_dir

        self.logger = logging.getLogger('CubeExp_v4')
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []

        console = logging.StreamHandler(
            open(sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False)
        )
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(console)

        log_file = self.run_dir / 'experiment.log'
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        self.logger.addHandler(file_handler)

        self.metrics: Dict[str, Any] = {
            'config': asdict(config),
            'runtime': {},
            'datasets': {},
        }

        self._stage_start = None

    def banner(self, text: str):
        width = 70
        self.logger.info("")
        self.logger.info("=" * (width + 2))
        self.logger.info(" " + text.center(width))
        self.logger.info("=" * (width + 2))
        self.logger.info("")

    @contextmanager
    def stage(self, name: str):
        self._stage_start = time.time()
        self.logger.info("")
        self.logger.info("-" * 70)
        self.logger.info(f"  STAGE: {name.upper()}")
        self.logger.info("-" * 70)
        self.logger.info("")
        try:
            yield
        finally:
            elapsed = time.time() - self._stage_start
            self.metrics['runtime'][name] = elapsed
            self.logger.info("")
            self.logger.info(f"  [OK] Completed '{name}' in {elapsed:.1f} seconds")

    def info(self, msg: str):
        self.logger.info(f"  {msg}")

    def detail(self, msg: str):
        self.logger.info(f"    -> {msg}")

    def success(self, msg: str):
        self.logger.info(f"  [OK] {msg}")

    def warning(self, msg: str):
        self.logger.warning(f"  [WARN] {msg}")

    def error(self, msg: str):
        self.logger.error(f"  [ERR] {msg}")

    def metric(self, name: str, value: Any, fmt: str = None):
        if fmt:
            formatted = fmt.format(value)
        elif isinstance(value, float):
            formatted = f"{value:.4f}"
        elif isinstance(value, int):
            formatted = f"{value:,}"
        else:
            formatted = str(value)
        self.logger.info(f"    * {name}: {formatted}")

    def table(self, headers: List[str], rows: List[List[Any]], title: str = ""):
        if title:
            self.logger.info(f"\n  {title}")
        widths = [len(str(h)) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                if i < len(widths):
                    widths[i] = max(widths[i], len(str(cell)))
        header_line = "  | " + " | ".join(f"{str(h):<{widths[i]}}" for i, h in enumerate(headers)) + " |"
        separator = "  |-" + "-|-".join("-" * w for w in widths) + "-|"
        self.logger.info(separator)
        self.logger.info(header_line)
        self.logger.info(separator)
        for row in rows:
            row_line = "  | " + " | ".join(f"{str(cell):<{widths[i]}}" for i, cell in enumerate(row)) + " |"
            self.logger.info(row_line)
        self.logger.info(separator)

    def progress(self, iterable, desc: str = "", total: int = None):
        return tqdm(iterable, desc=f"  {desc}", total=total, ncols=80, leave=True)

    def elapsed(self) -> str:
        delta = datetime.now() - self.start_time
        return str(delta).split('.')[0]

    def save_metrics(self, filename: str = "metrics.json"):
        filepath = self.run_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)
        self.success(f"Metrics saved: {filepath}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           DATA LOADING                                     ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class MNISTLoader:
    """Loads MNIST dataset via torchvision."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.data_dir = config.mnist_data_dir

    def load(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        self.logger.info("Loading MNIST dataset...")
        train_ds = torchvision.datasets.MNIST(
            root=self.data_dir, train=True, download=True
        )
        test_ds = torchvision.datasets.MNIST(
            root=self.data_dir, train=False, download=True
        )
        X_train = train_ds.data.numpy().astype(np.float32)
        y_train = train_ds.targets.numpy()
        X_test = test_ds.data.numpy().astype(np.float32)
        y_test = test_ds.targets.numpy()

        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)

        # Shape: (N, 28, 28) -> (N, 1, 28, 28)
        X = X[:, np.newaxis, :, :]

        class_names = [str(i) for i in range(10)]
        self.logger.success(f"MNIST loaded: {X.shape[0]:,} samples, shape {X.shape[1:]}")
        return X, y, class_names


class CIFAR10Loader:
    """Loads CIFAR-10 dataset via torchvision."""

    CIFAR10_CLASSES = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.data_dir = config.cifar_data_dir

    def load(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        self.logger.info("Loading CIFAR-10 dataset...")
        train_ds = torchvision.datasets.CIFAR10(
            root=self.data_dir, train=True, download=True
        )
        test_ds = torchvision.datasets.CIFAR10(
            root=self.data_dir, train=False, download=True
        )
        X_train = np.array(train_ds.data, dtype=np.float32)
        y_train = np.array(train_ds.targets)
        X_test = np.array(test_ds.data, dtype=np.float32)
        y_test = np.array(test_ds.targets)

        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)

        # Shape: (N, 32, 32, 3) -> (N, 3, 32, 32)
        X = X.transpose(0, 3, 1, 2)

        self.logger.success(f"CIFAR-10 loaded: {X.shape[0]:,} samples, shape {X.shape[1:]}")
        return X, y, self.CIFAR10_CLASSES


class CIFAR100Loader:
    """Loads CIFAR-100 dataset via torchvision."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.data_dir = config.cifar_data_dir

    def load(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        self.logger.info("Loading CIFAR-100 dataset...")
        train_ds = torchvision.datasets.CIFAR100(
            root=self.data_dir, train=True, download=True
        )
        test_ds = torchvision.datasets.CIFAR100(
            root=self.data_dir, train=False, download=True
        )
        X_train = np.array(train_ds.data, dtype=np.float32)
        y_train = np.array(train_ds.targets)
        X_test = np.array(test_ds.data, dtype=np.float32)
        y_test = np.array(test_ds.targets)

        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)

        # Shape: (N, 32, 32, 3) -> (N, 3, 32, 32)
        X = X.transpose(0, 3, 1, 2)

        # CIFAR-100 fine-label class names from torchvision metadata
        class_names = train_ds.classes

        self.logger.success(f"CIFAR-100 loaded: {X.shape[0]:,} samples, {len(class_names)} classes, shape {X.shape[1:]}")
        return X, y, class_names


class CICIDS2017Loader:
    """Loads and preprocesses CICIDS2017 dataset."""

    COLUMNS_TO_DROP = [
        'Flow ID', 'Source IP', 'Source Port', 'Destination IP',
        'Timestamp', 'Fwd Header Length.1'
    ]
    EXPECTED_FEATURES = 78

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.data_dir = Path(config.data_dir)
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: Optional[List[str]] = None
        self.scaler: Optional[StandardScaler] = None

    def check_dataset_exists(self) -> bool:
        csv_files = list(self.data_dir.glob("**/*.csv"))
        return len(csv_files) > 0

    def download_dataset(self) -> None:
        base_url = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main"
        csv_files = [
            "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
            "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
            "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            "Monday-WorkingHours.pcap_ISCX.csv",
            "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
            "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
            "Tuesday-WorkingHours.pcap_ISCX.csv",
            "Wednesday-workingHours.pcap_ISCX.csv",
        ]
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Downloading CICIDS2017 dataset from HuggingFace...")

        def _progress_hook(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(block_num * block_size / total_size * 100, 100.0)
                if block_num == 0 or int(pct) % 20 == 0:
                    self.logger.info(f"    Progress: {pct:5.1f}%")

        for i, filename in enumerate(csv_files, 1):
            dest = self.data_dir / filename
            if dest.exists():
                self.logger.detail(f"[{i}/{len(csv_files)}] Already exists: {filename}")
                continue
            url = f"{base_url}/{urllib.parse.quote(filename)}"
            self.logger.info(f"  [{i}/{len(csv_files)}] Downloading: {filename}")
            try:
                urllib.request.urlretrieve(url, str(dest), reporthook=_progress_hook)
            except Exception as e:
                self.logger.error(f"Download failed for {filename}: {e}")
                if dest.exists():
                    dest.unlink()
                raise
        self.logger.success("All CICIDS2017 CSV files downloaded.")

    def load_raw_data(self) -> pd.DataFrame:
        self.logger.info("Searching for CICIDS2017 CSV files...")
        csv_files = sorted(self.data_dir.glob("**/*.csv"))
        if not csv_files:
            self.logger.error(f"No CSV files found in {self.data_dir}")
            raise FileNotFoundError(f"CICIDS2017 dataset not found in {self.data_dir}")
        self.logger.success(f"Found {len(csv_files)} CSV files")
        dataframes = []
        for csv_file in csv_files:
            self.logger.detail(f"Loading: {csv_file.name}")
            try:
                df = pd.read_csv(csv_file, low_memory=False, encoding='utf-8')
                df.columns = df.columns.str.strip()
                dataframes.append(df)
                self.logger.detail(f"  Loaded {len(df):,} rows")
            except Exception as e:
                self.logger.warning(f"  Failed to load {csv_file.name}: {e}")
        if not dataframes:
            raise ValueError("No data files could be loaded")
        df_combined = pd.concat(dataframes, ignore_index=True)
        self.logger.success(f"Total raw records: {len(df_combined):,}")
        return df_combined

    def clean_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        self.logger.info("Cleaning CICIDS2017 data...")
        initial_rows = len(df)

        # Find label column (CICIDS CSVs sometimes have leading space)
        label_col = None
        for col in [' Label', 'Label', 'label']:
            if col in df.columns:
                label_col = col
                break
        if label_col is None:
            raise ValueError(f"Label column not found. Columns: {df.columns.tolist()[:10]}...")
        self.logger.detail(f"Label column: '{label_col}'")

        # Strip whitespace from label values (CICIDS labels have leading spaces)
        df[label_col] = df[label_col].astype(str).str.strip()

        # Remove exact duplicate rows (prevents data leakage across splits)
        n_before_dedup = len(df)
        df = df.drop_duplicates()
        n_dropped_dupes = n_before_dedup - len(df)
        if n_dropped_dupes > 0:
            self.logger.detail(f"Removed {n_dropped_dupes:,} duplicate rows ({100*n_dropped_dupes/n_before_dedup:.1f}%)")

        y_raw = df[label_col].values
        feature_df = df.drop(columns=[label_col], errors='ignore')
        for col in self.COLUMNS_TO_DROP:
            if col in feature_df.columns:
                feature_df = feature_df.drop(columns=[col])
        numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_df = feature_df[numeric_cols]
        self.logger.detail(f"Numeric features: {len(numeric_cols)}")
        self.feature_names = numeric_cols

        # Remove infinities and NaN rows
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        valid_mask = ~feature_df.isna().any(axis=1)
        n_nan_dropped = (~valid_mask).sum()
        X = feature_df[valid_mask].values.astype(np.float32)
        y_raw = y_raw[valid_mask.values]
        self.logger.detail(f"Dropped {n_nan_dropped:,} rows with NaN/Inf")
        self.logger.detail(f"Samples after cleaning: {len(X):,} (from {initial_rows:,} raw)")

        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(y_raw)
        n_features = X.shape[1]
        if n_features != self.EXPECTED_FEATURES:
            self.logger.warning(f"Feature count {n_features} differs from expected {self.EXPECTED_FEATURES}")
            if n_features > self.EXPECTED_FEATURES:
                X = X[:, :self.EXPECTED_FEATURES]
                self.feature_names = self.feature_names[:self.EXPECTED_FEATURES]
            elif n_features < self.EXPECTED_FEATURES:
                padding = np.zeros((X.shape[0], self.EXPECTED_FEATURES - n_features), dtype=np.float32)
                X = np.concatenate([X, padding], axis=1)
                self.feature_names.extend([f'pad_{i}' for i in range(self.EXPECTED_FEATURES - n_features)])
        return X, y

    def get_class_distribution(self, y: np.ndarray) -> Dict[str, int]:
        unique, counts = np.unique(y, return_counts=True)
        distribution = {}
        for idx, count in zip(unique, counts):
            class_name = self.label_encoder.classes_[idx]
            distribution[class_name] = int(count)
        return distribution


class UNSWNB15Loader:
    """Loads and preprocesses UNSW-NB15 dataset.

    UNSW-NB15 contains ~2.5M records with 10 classes:
      Normal, Fuzzers, Analysis, Backdoors, DoS, Exploits,
      Generic, Reconnaissance, Shellcode, Worms.

    After cleaning (removing IPs, labels, non-numeric columns), the dataset
    yields ~42 numeric features, reshaped to a 6×7 grid.

    Data source: https://research.unsw.edu.au/projects/unsw-nb15-dataset
    Fallback:    Kaggle or HuggingFace mirrors.
    """

    # Full column names for the raw UNSW-NB15 CSVs (49 columns total).
    # Used when loading headerless CSV files (UNSW-NB15_1.csv through _4.csv).
    RAW_COLUMN_NAMES = [
        'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur',
        'sbytes', 'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service',
        'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb',
        'dtcpb', 'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len',
        'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt', 'Dintpkt',
        'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl',
        'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src',
        'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm',
        'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'attack_cat', 'label',
    ]
    COLUMNS_TO_DROP = [
        'id', 'srcip', 'sport', 'dstip', 'dsport',
    ]
    # ~42 numeric features after removing labels, IPs, and non-numeric columns
    EXPECTED_FEATURES = 42
    LABEL_COL_CANDIDATES = ['attack_cat', 'Attack category']
    BINARY_LABEL_COL = 'label'  # 0=Normal, 1=Attack (fallback if attack_cat missing)

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.data_dir = Path(config.unsw_data_dir)
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: Optional[List[str]] = None
        self.scaler: Optional[StandardScaler] = None

    def check_dataset_exists(self) -> bool:
        csv_files = list(self.data_dir.glob("**/*.csv"))
        return len(csv_files) > 0

    # Mirror URLs to try in order (some may require auth or go offline)
    MIRROR_URLS = [
        "https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master",
        "https://huggingface.co/datasets/rdpahalern/UNSW-NB15/resolve/main",
    ]

    def download_dataset(self) -> None:
        """Download UNSW-NB15 CSV files from public mirrors (tries multiple)."""
        csv_files = [
            "UNSW-NB15_1.csv",
            "UNSW-NB15_2.csv",
            "UNSW-NB15_3.csv",
            "UNSW-NB15_4.csv",
            "UNSW-NB15_features.csv",
        ]
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Downloading UNSW-NB15 dataset...")

        def _progress_hook(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(block_num * block_size / total_size * 100, 100.0)
                if block_num == 0 or int(pct) % 20 == 0:
                    self.logger.info(f"    Progress: {pct:5.1f}%")

        for i, filename in enumerate(csv_files, 1):
            dest = self.data_dir / filename
            if dest.exists():
                self.logger.detail(f"[{i}/{len(csv_files)}] Already exists: {filename}")
                continue

            downloaded = False
            for base_url in self.MIRROR_URLS:
                url = f"{base_url}/{urllib.parse.quote(filename)}"
                self.logger.info(f"  [{i}/{len(csv_files)}] Trying: {url}")
                try:
                    urllib.request.urlretrieve(url, str(dest), reporthook=_progress_hook)
                    downloaded = True
                    break
                except Exception as e:
                    self.logger.warning(f"    Mirror failed: {e}")
                    if dest.exists():
                        dest.unlink()

            if not downloaded:
                self.logger.error(
                    f"Could not download {filename} from any mirror.\n"
                    f"  Please download UNSW-NB15 manually and place CSV files in:\n"
                    f"    {self.data_dir.resolve()}\n"
                    f"  Sources:\n"
                    f"    - https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
                    f"    - https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15\n"
                )
                raise FileNotFoundError(
                    f"UNSW-NB15 auto-download failed. Place CSVs in {self.data_dir.resolve()}"
                )
        self.logger.success("All UNSW-NB15 CSV files downloaded.")

    def _has_known_headers(self, df: pd.DataFrame) -> bool:
        """Check if DataFrame has recognisable UNSW-NB15 column names."""
        known = {'attack_cat', 'srcip', 'proto', 'service', 'label', 'dur'}
        return len(known.intersection(set(df.columns))) >= 2

    def load_raw_data(self) -> pd.DataFrame:
        self.logger.info("Searching for UNSW-NB15 CSV files...")
        csv_files = sorted(self.data_dir.glob("**/*.csv"))
        # Exclude the features-description file from data loading
        data_files = [f for f in csv_files if 'features' not in f.name.lower()
                      and 'list' not in f.name.lower()]
        if not data_files:
            self.logger.error(f"No data CSV files found in {self.data_dir}")
            raise FileNotFoundError(f"UNSW-NB15 dataset not found in {self.data_dir}")
        self.logger.success(f"Found {len(data_files)} data CSV files")
        dataframes = []
        for csv_file in data_files:
            self.logger.detail(f"Loading: {csv_file.name}")
            try:
                df = pd.read_csv(csv_file, low_memory=False, encoding='utf-8-sig')
                df.columns = df.columns.str.strip()

                # Detect headerless CSVs: if no known column names are found
                # and column count matches expected raw format, apply headers
                if not self._has_known_headers(df):
                    if len(df.columns) == len(self.RAW_COLUMN_NAMES):
                        self.logger.warning(f"  No headers detected in {csv_file.name}, applying known column names")
                        # Re-read with no header row
                        df = pd.read_csv(csv_file, low_memory=False, encoding='utf-8-sig',
                                         header=None, names=self.RAW_COLUMN_NAMES)
                    elif len(df.columns) == len(self.RAW_COLUMN_NAMES) - 1:
                        # Some versions omit the 'label' column
                        self.logger.warning(f"  No headers detected ({len(df.columns)} cols), applying column names")
                        df = pd.read_csv(csv_file, low_memory=False, encoding='utf-8-sig',
                                         header=None, names=self.RAW_COLUMN_NAMES[:len(df.columns)])
                    else:
                        self.logger.warning(f"  Unknown column format ({len(df.columns)} cols) in {csv_file.name}")

                dataframes.append(df)
                self.logger.detail(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
            except Exception as e:
                self.logger.warning(f"  Failed to load {csv_file.name}: {e}")
        if not dataframes:
            raise ValueError("No UNSW-NB15 data files could be loaded")
        df_combined = pd.concat(dataframes, ignore_index=True)
        self.logger.success(f"Total raw records: {len(df_combined):,}")
        return df_combined

    def clean_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        self.logger.info("Cleaning UNSW-NB15 data...")
        initial_rows = len(df)

        # Find attack category label column
        label_col = None
        for col in self.LABEL_COL_CANDIDATES:
            if col in df.columns:
                label_col = col
                break
        if label_col is None:
            # Fallback: use binary label column and map 0->Normal, 1->Attack
            if self.BINARY_LABEL_COL in df.columns:
                label_col = self.BINARY_LABEL_COL
                self.logger.warning(f"Using binary label column '{label_col}' (0=Normal, 1=Attack)")
            else:
                raise ValueError(f"Label column not found. Columns: {df.columns.tolist()[:15]}...")
        self.logger.detail(f"Label column: '{label_col}'")

        # Strip whitespace from label values and clean empty labels IN the DataFrame
        # so that drop_duplicates uses the cleaned labels
        df[label_col] = df[label_col].astype(str).str.strip()
        df[label_col] = df[label_col].replace(['', ' ', 'nan', 'NaN'], 'Normal')

        # Remove exact duplicate rows (prevents data leakage across splits)
        n_before_dedup = len(df)
        df = df.drop_duplicates()
        n_dropped_dupes = n_before_dedup - len(df)
        if n_dropped_dupes > 0:
            self.logger.detail(f"Removed {n_dropped_dupes:,} duplicate rows ({100*n_dropped_dupes/n_before_dedup:.1f}%)")

        y_raw = df[label_col].values

        feature_df = df.drop(columns=[label_col], errors='ignore')
        # Also drop the binary label if we're using attack_cat
        if self.BINARY_LABEL_COL in feature_df.columns and label_col != self.BINARY_LABEL_COL:
            feature_df = feature_df.drop(columns=[self.BINARY_LABEL_COL], errors='ignore')

        for col in self.COLUMNS_TO_DROP:
            if col in feature_df.columns:
                feature_df = feature_df.drop(columns=[col])

        # Keep only numeric columns
        numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_df = feature_df[numeric_cols]
        self.logger.detail(f"Numeric features: {len(numeric_cols)}")
        self.feature_names = numeric_cols

        # Clean infinities and NaN
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        valid_mask = ~feature_df.isna().any(axis=1)
        n_nan_dropped = (~valid_mask).sum()
        X = feature_df[valid_mask].values.astype(np.float32)
        y_raw = y_raw[valid_mask.values]
        self.logger.detail(f"Dropped {n_nan_dropped:,} rows with NaN/Inf")
        self.logger.detail(f"Samples after cleaning: {len(X):,} (from {initial_rows:,} raw)")

        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(y_raw)

        # Adjust to expected feature count
        n_features = X.shape[1]
        if n_features != self.EXPECTED_FEATURES:
            self.logger.warning(f"Feature count {n_features} differs from expected {self.EXPECTED_FEATURES}")
            if n_features > self.EXPECTED_FEATURES:
                X = X[:, :self.EXPECTED_FEATURES]
                self.feature_names = self.feature_names[:self.EXPECTED_FEATURES]
            elif n_features < self.EXPECTED_FEATURES:
                padding = np.zeros((X.shape[0], self.EXPECTED_FEATURES - n_features), dtype=np.float32)
                X = np.concatenate([X, padding], axis=1)
                self.feature_names.extend([f'pad_{i}' for i in range(self.EXPECTED_FEATURES - n_features)])

        return X, y

    def get_class_distribution(self, y: np.ndarray) -> Dict[str, int]:
        unique, counts = np.unique(y, return_counts=True)
        distribution = {}
        for idx, count in zip(unique, counts):
            class_name = self.label_encoder.classes_[idx]
            distribution[class_name] = int(count)
        return distribution


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           DATA PREPARATION                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class DataPreparer:
    """Handles data splitting with NO DATA LEAKAGE.

    For MNIST/CIFAR-10/CIFAR-100: normalise by /255.0 (pixel data).
    For CICIDS/UNSW-NB15: StandardScaler fitted on training data only.
    """

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.scaler: Optional[StandardScaler] = None

    def create_splits(self, X: np.ndarray, y: np.ndarray,
                      n_classes: int, class_names: List[str],
                      dataset_type: str = "cicids") -> Dict[str, Any]:
        """Create train/val/test splits.

        Args:
            dataset_type: 'mnist', 'cifar10', 'cifar100', 'cicids', or 'unsw_nb15'.
                          Controls normalisation strategy.
        """
        self.logger.info("Creating train/val/test splits...")
        self.logger.info("  DATA LEAKAGE PREVENTION ACTIVE")

        # STEP 1: Split raw data before preprocessing
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=self.config.test_ratio,
            random_state=self.config.random_seed, stratify=y
        )
        val_ratio_adjusted = self.config.val_ratio / (self.config.train_ratio + self.config.val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio_adjusted,
            random_state=self.config.random_seed, stratify=y_temp
        )

        self.logger.detail(f"Training:   {len(y_train):>10,} samples ({100*len(y_train)/len(y):.1f}%)")
        self.logger.detail(f"Validation: {len(y_val):>10,} samples ({100*len(y_val)/len(y):.1f}%)")
        self.logger.detail(f"Test:       {len(y_test):>10,} samples ({100*len(y_test)/len(y):.1f}%)")

        # Verify stratification
        self._verify_stratification(y, y_train, y_val, y_test, n_classes)

        # STEP 2: Normalise based on dataset type
        IMAGE_DATASETS = ("mnist", "cifar10", "cifar100")
        if dataset_type in IMAGE_DATASETS:
            # Pixel data: simple /255.0 normalisation
            X_train = X_train.astype(np.float32) / 255.0
            X_val = X_val.astype(np.float32) / 255.0
            X_test = X_test.astype(np.float32) / 255.0
            self.logger.detail(f"Normalisation: /255.0 (pixel data)")
            input_shape = X_train.shape[1:]  # (C, H, W) already
        else:
            # Tabular data: StandardScaler fitted on training data ONLY
            n_samples = X_train.shape[0]
            X_train_flat = X_train.reshape(n_samples, -1)
            self.scaler = StandardScaler()
            X_train_flat = self.scaler.fit_transform(X_train_flat)
            X_val_flat = self.scaler.transform(X_val.reshape(X_val.shape[0], -1))
            X_test_flat = self.scaler.transform(X_test.reshape(X_test.shape[0], -1))

            # Use per-dataset grid dimensions
            h, w = self.config.dataset_grids.get(
                dataset_type,
                (self.config.grid_height, self.config.grid_width)
            )
            X_train = X_train_flat.reshape(-1, 1, h, w).astype(np.float32)
            X_val = X_val_flat.reshape(-1, 1, h, w).astype(np.float32)
            X_test = X_test_flat.reshape(-1, 1, h, w).astype(np.float32)
            input_shape = (1, h, w)
            self.logger.detail(f"Normalisation: StandardScaler (fitted on train only)")
            self.logger.detail(f"Grid shape: {h}x{w} = {h*w} features")

        in_channels = int(X_train.shape[1])
        input_features = int(np.prod(X_train.shape[1:]))

        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'scaler': self.scaler,
            'n_classes': n_classes,
            'class_names': class_names,
            'in_channels': in_channels,
            'input_features': input_features,
            'input_shape': input_shape,
        }

    def _verify_stratification(
        self,
        y_all: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        y_test: np.ndarray,
        n_classes: int
    ):
        """Verify class distributions are similar across splits."""
        dist_all = np.bincount(y_all, minlength=n_classes) / len(y_all)
        dist_train = np.bincount(y_train, minlength=n_classes) / len(y_train)
        dist_val = np.bincount(y_val, minlength=n_classes) / len(y_val)
        dist_test = np.bincount(y_test, minlength=n_classes) / len(y_test)

        max_dev_train = np.abs(dist_all - dist_train).max()
        max_dev_val = np.abs(dist_all - dist_val).max()
        max_dev_test = np.abs(dist_all - dist_test).max()

        max_deviation = max(max_dev_train, max_dev_val, max_dev_test)

        if max_deviation < 0.02:
            self.logger.success(f"Stratification verified: max deviation {max_deviation:.3f}")
        else:
            self.logger.warning(f"Class distribution deviation: {max_deviation:.3f}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MODEL ARCHITECTURES                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class CubeBottleneckNet(nn.Module):
    """3D Cube Bottleneck Network - parameterised by in_channels."""

    def __init__(self, num_classes: int, cube_size: int = 4,
                 in_channels: int = 1, dropout: float = 0.3):
        super().__init__()
        self.cube_size = cube_size
        self.num_classes = num_classes
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((cube_size, cube_size)),
            nn.Conv2d(128, cube_size, kernel_size=1), nn.BatchNorm2d(cube_size), nn.ReLU(inplace=True),
        )
        bottleneck_size = cube_size ** 3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(bottleneck_size, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        self._bottleneck = None
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        cube = self.encoder(x)
        self._bottleneck = cube.detach()
        return self.classifier(cube)

    def get_bottleneck(self):
        if self._bottleneck is None:
            return None
        return self._bottleneck.view(self._bottleneck.size(0), -1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FlatBaselineNet(nn.Module):
    """Flat MLP baseline with same bottleneck capacity (64 values)."""

    def __init__(self, num_classes: int, input_features: int = 78,
                 bottleneck_size: int = 64, dropout: float = 0.3):
        super().__init__()
        self.bottleneck_size = bottleneck_size
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, bottleneck_size), nn.BatchNorm1d(bottleneck_size), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(bottleneck_size, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        self._bottleneck = None

    def forward(self, x):
        bottleneck = self.encoder(x)
        self._bottleneck = bottleneck.detach()
        return self.classifier(bottleneck)

    def get_bottleneck(self):
        return self._bottleneck

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    LIVE TRAINING VISUALISER (v3 NEW)                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class LiveTrainingVisualiser:
    """Saves updated training curve plots after each epoch."""

    def __init__(self, output_dir: Path, model_name: str):
        self.output_dir = output_dir
        self.safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.lrs = []

    def update(self, epoch: int, train_loss: float, val_loss: float,
               train_acc: float, val_acc: float, lr: float):
        """Record metrics and save updated plot."""
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accs.append(train_acc)
        self.val_accs.append(val_acc)
        self.lrs.append(lr)

        epochs = range(1, len(self.train_losses) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle(f'{self.safe_name} - Live Training (epoch {epoch})', fontsize=13, fontweight='bold')

        # Loss
        axes[0].plot(epochs, self.train_losses, 'b-o', markersize=3, label='Train')
        axes[0].plot(epochs, self.val_losses, 'r-o', markersize=3, label='Val')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].set_title('Loss')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(epochs, self.train_accs, 'b-o', markersize=3, label='Train')
        axes[1].plot(epochs, self.val_accs, 'r-o', markersize=3, label='Val')
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)'); axes[1].set_title('Accuracy')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        # LR
        axes[2].plot(epochs, self.lrs, 'g-o', markersize=3)
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('LR'); axes[2].set_title('Learning Rate')
        axes[2].set_yscale('log'); axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / f'{self.safe_name}_live_training.png'
        plt.savefig(filepath, dpi=120, bbox_inches='tight')
        plt.close()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           TRAINING                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class Trainer:
    """Training loop with validation, early stopping, and live visualisation."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger,
                 device: torch.device, output_dir: Optional[Path] = None):
        self.config = config
        self.logger = logger
        self.device = device
        self.output_dir = output_dir or logger.run_dir
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}

    def train(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
              model_name: str = "Model") -> nn.Module:

        self.logger.info(f"Training: {model_name}")
        self.logger.metric("Parameters", model.count_parameters())
        self.logger.metric("Batch size", self.config.batch_size)
        self.logger.metric("Learning rate", self.config.learning_rate)

        model = model.to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate,
                                       weight_decay=self.config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.epochs)

        # Live visualiser
        live_viz = LiveTrainingVisualiser(self.output_dir, model_name)

        # Per-epoch CSV log (persisted to disk every epoch)
        safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        csv_path = self.output_dir / f'{safe_name}_epoch_log.csv'
        with open(csv_path, 'w') as f:
            f.write('epoch,train_loss,train_acc,val_loss,val_acc,lr,overfit_gap,status\n')
        self.logger.detail(f"Epoch log: {csv_path}")

        # Best model checkpoint path
        checkpoint_path = self.output_dir / f'{safe_name}_best_checkpoint.pt'

        best_val_acc = 0.0
        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0

        self.logger.info("  Epoch | Train Loss | Train Acc |  Val Loss  |  Val Acc  | Overfit |   LR    | Status")
        self.logger.info("  ------+------------+-----------+------------+-----------+---------+---------+--------")

        for epoch in range(self.config.epochs):
            # --- Training ---
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            train_bar = tqdm(train_loader,
                             desc=f"  Epoch {epoch+1:>2}/{self.config.epochs} [train]",
                             ncols=90, leave=False)
            for X_batch, y_batch in train_bar:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * X_batch.size(0)
                _, preds = outputs.max(1)
                train_total += y_batch.size(0)
                train_correct += preds.eq(y_batch).sum().item()
                # Update progress bar with running metrics
                train_bar.set_postfix(loss=f'{train_loss/train_total:.4f}',
                                       acc=f'{100.*train_correct/train_total:.1f}%')
            train_loss /= train_total
            train_acc = 100.0 * train_correct / train_total

            # --- Validation ---
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                val_bar = tqdm(val_loader,
                               desc=f"  Epoch {epoch+1:>2}/{self.config.epochs} [ val ]",
                               ncols=90, leave=False)
                for X_batch, y_batch in val_bar:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
                    _, preds = outputs.max(1)
                    val_total += y_batch.size(0)
                    val_correct += preds.eq(y_batch).sum().item()
            val_loss /= val_total
            val_acc = 100.0 * val_correct / val_total
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            # Overfitting gap diagnostic
            overfit_gap = train_acc - val_acc

            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)

            # Live visualisation update
            if (epoch + 1) % self.config.live_plot_interval == 0:
                live_viz.update(epoch + 1, train_loss, val_loss, train_acc, val_acc, current_lr)

            # Early stopping: improve on EITHER val_acc OR val_loss
            status = ""
            improved = False
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                improved = True
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                improved = True

            if improved:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                status = "* Best"
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    status = "STOP"

            # Flag large overfitting gaps
            overfit_flag = "!!" if overfit_gap > 10.0 else ""

            self.logger.info(
                f"  {epoch+1:5d} | {train_loss:10.4f} | {train_acc:8.2f}% | "
                f"{val_loss:10.4f} | {val_acc:8.2f}% | {overfit_gap:+5.1f}%{overfit_flag} | "
                f"{current_lr:.5f} | {status}"
            )

            # Persist epoch metrics to CSV (append mode — survives crashes)
            with open(csv_path, 'a') as f:
                f.write(f'{epoch+1},{train_loss:.6f},{train_acc:.4f},'
                        f'{val_loss:.6f},{val_acc:.4f},{current_lr:.8f},'
                        f'{overfit_gap:.2f},{status.strip()}\n')

            # Save best model checkpoint to disk
            if improved and best_state is not None:
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': best_state,
                    'val_acc': best_val_acc,
                    'val_loss': best_val_loss,
                    'history': self.history,
                }, checkpoint_path)

            if patience_counter >= self.config.early_stopping_patience:
                self.logger.warning(f"Early stopping at epoch {epoch+1}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)
            model = model.to(self.device)

        # Final overfitting diagnostic
        final_gap = self.history['train_acc'][-1] - self.history['val_acc'][-1]
        if final_gap > 15.0:
            self.logger.warning(f"Significant overfitting detected: train-val gap = {final_gap:.1f}%")
        elif final_gap > 5.0:
            self.logger.info(f"  Moderate train-val gap: {final_gap:.1f}%")

        self.logger.success(f"Training complete. Best val accuracy: {best_val_acc:.2f}%")
        return model


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   EVALUATION & MULTI-PC ANALYSIS (v3 CORE)                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class Evaluator:
    """Comprehensive evaluation with multi-PC analysis."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger, device: torch.device):
        self.config = config
        self.logger = logger
        self.device = device

    def evaluate(self, model: nn.Module, test_loader: DataLoader,
                 class_names: List[str]) -> Dict[str, Any]:
        model.eval()
        all_preds, all_labels, all_probs, all_bottlenecks = [], [], [], []

        with torch.no_grad():
            for X_batch, y_batch in self.logger.progress(test_loader, "Testing"):
                X_batch = X_batch.to(self.device)
                outputs = model(X_batch)
                probs = F.softmax(outputs, dim=1)
                _, preds = outputs.max(1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(y_batch.numpy())
                all_probs.append(probs.cpu().numpy())
                bottleneck = model.get_bottleneck()
                if bottleneck is not None:
                    all_bottlenecks.append(bottleneck.cpu().numpy())

        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        probs = np.vstack(all_probs)
        bottlenecks = np.vstack(all_bottlenecks) if all_bottlenecks else None

        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)
        per_class_report = classification_report(labels, preds, target_names=class_names, output_dict=True, zero_division=0)
        confidences = probs.max(axis=1)
        correct_mask = (preds == labels)

        # v4: Continuous difficulty = 1 - confidence
        difficulty = 1.0 - confidences

        self.logger.info("Test Set Results:")
        self.logger.metric("Accuracy", f"{accuracy*100:.2f}%")
        self.logger.metric("Precision (weighted)", f"{precision*100:.2f}%")
        self.logger.metric("Recall (weighted)", f"{recall*100:.2f}%")
        self.logger.metric("F1 Score (weighted)", f"{f1*100:.2f}%")
        self.logger.metric("Mean difficulty", f"{difficulty.mean():.4f}")

        return {
            'predictions': preds, 'labels': labels, 'probabilities': probs,
            'confidences': confidences, 'difficulty': difficulty,
            'correct_mask': correct_mask,
            'bottlenecks': bottlenecks, 'accuracy': accuracy,
            'precision': precision, 'recall': recall, 'f1': f1,
            'per_class': per_class_report, 'class_names': class_names
        }

    # ═══════════════════════════════════════════════════════════════════════
    # v3 CORE: Multi-PC Analysis (PC1 through PC5)
    # ═══════════════════════════════════════════════════════════════════════

    @staticmethod
    def compute_fisher_ratio(pc_values: np.ndarray, labels: np.ndarray) -> float:
        """Fisher ratio: between-class variance / within-class variance.

        Fisher = sum(n_c * (mu_c - mu_global)^2) / sum(n_c * sigma_c^2)
        """
        mu_global = pc_values.mean()
        unique_classes = np.unique(labels)
        between = 0.0
        within = 0.0
        for c in unique_classes:
            mask = labels == c
            n_c = mask.sum()
            if n_c < 2:
                continue
            mu_c = pc_values[mask].mean()
            sigma_c_sq = pc_values[mask].var()
            between += n_c * (mu_c - mu_global) ** 2
            within += n_c * sigma_c_sq
        if within < 1e-12:
            return 0.0
        return float(between / within)

    def analyse_multi_pc(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyse PC1 through PC5 individually for difficulty encoding.

        For each PC we compute:
          - Pearson & Spearman correlation with confidence AND difficulty
          - Point-biserial correlation with correctness
          - Mann-Whitney U test: correct vs incorrect samples
          - KS test: correct vs incorrect distributions
          - Cohen's d effect size
          - Fisher ratio (class separability)
          - Per-class mean PC value, difficulty, and accuracy correlation
        """
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("  MULTI-PC DIFFICULTY ANALYSIS (PC1 through PC5)")
        self.logger.info("=" * 60)

        bottlenecks = results['bottlenecks']
        labels = results['labels']
        confidences = results['confidences']
        difficulty = results['difficulty']
        correct_mask = results['correct_mask']
        class_names = results['class_names']

        if bottlenecks is None:
            self.logger.warning("No bottleneck data available")
            return {}

        n_components = min(self.config.pca_components, bottlenecks.shape[1])
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(bottlenecks)

        # Variance explained
        self.logger.info("")
        self.logger.info("PCA Variance Explained:")
        cumulative = 0
        for i in range(min(self.config.num_pcs_to_analyse + 2, n_components)):
            var = pca.explained_variance_ratio_[i] * 100
            cumulative += var
            self.logger.detail(f"PC{i+1}: {var:.1f}% (cumulative: {cumulative:.1f}%)")

        # Analyse each PC
        num_pcs = min(self.config.num_pcs_to_analyse, n_components)
        pc_analyses = {}

        summary_rows = []

        for pc_idx in range(num_pcs):
            pc_num = pc_idx + 1
            pc_values = pca_result[:, pc_idx]

            self.logger.info("")
            self.logger.info(f"  --- PC{pc_num} Analysis ---")

            # Correlations with confidence
            corr_pearson, p_pearson = stats.pearsonr(pc_values, confidences)
            corr_spearman, p_spearman = stats.spearmanr(pc_values, confidences)

            # v4: Correlations with continuous difficulty
            corr_diff_pearson, p_diff_pearson = stats.pearsonr(pc_values, difficulty)
            corr_diff_spearman, p_diff_spearman = stats.spearmanr(pc_values, difficulty)

            # Fisher ratio (class separability)
            fisher_ratio = self.compute_fisher_ratio(pc_values, labels)

            # Point-biserial with correctness
            corr_correct, p_correct = stats.pointbiserialr(correct_mask.astype(int), pc_values)

            # Mann-Whitney U: correct vs incorrect
            correct_pc = pc_values[correct_mask]
            incorrect_pc = pc_values[~correct_mask]
            if len(incorrect_pc) > 0:
                mw_stat, mw_p = mannwhitneyu(correct_pc, incorrect_pc, alternative='two-sided')
            else:
                mw_stat, mw_p = 0, 1.0

            # KS test: correct vs incorrect
            if len(incorrect_pc) > 0:
                ks_stat, ks_p = ks_2samp(correct_pc, incorrect_pc)
            else:
                ks_stat, ks_p = 0, 1.0

            # Cohen's d effect size
            if len(incorrect_pc) > 0:
                pooled_std = np.sqrt((correct_pc.std()**2 + incorrect_pc.std()**2) / 2)
                cohens_d = (correct_pc.mean() - incorrect_pc.mean()) / pooled_std if pooled_std > 0 else 0
            else:
                cohens_d = 0

            self.logger.detail(f"Pearson r (confidence):  {corr_pearson:+.4f}  (p={p_pearson:.2e})")
            self.logger.detail(f"Pearson r (difficulty):  {corr_diff_pearson:+.4f}  (p={p_diff_pearson:.2e})")
            self.logger.detail(f"Spearman rho (conf):     {corr_spearman:+.4f}  (p={p_spearman:.2e})")
            self.logger.detail(f"Spearman rho (diff):     {corr_diff_spearman:+.4f}  (p={p_diff_spearman:.2e})")
            self.logger.detail(f"Fisher ratio:            {fisher_ratio:.4f}")
            self.logger.detail(f"Point-biserial (correct):{corr_correct:+.4f}  (p={p_correct:.2e})")
            self.logger.detail(f"Mann-Whitney U:          stat={mw_stat:.0f}  (p={mw_p:.2e})")
            self.logger.detail(f"KS test:                 D={ks_stat:.4f}  (p={ks_p:.2e})")
            self.logger.detail(f"Cohen's d:               {cohens_d:+.4f}")

            # Interpretation
            if abs(corr_pearson) > 0.1 and p_pearson < 0.05:
                if corr_pearson < 0:
                    interp = "DIFF: hi PC=hard"
                else:
                    interp = "EASY: hi PC=easy"
            else:
                interp = "NOT SIGNIFICANT"

            self.logger.detail(f"Interpretation: {interp}")

            # Per-class analysis
            class_stats = []
            for i, cname in enumerate(class_names):
                mask = labels == i
                n_samples = mask.sum()
                if n_samples < self.config.min_samples_per_class:
                    continue
                class_pc = pc_values[mask]
                class_conf = confidences[mask]
                class_diff = difficulty[mask]
                class_acc = correct_mask[mask].mean()
                class_stats.append({
                    'class': cname,
                    'n_samples': int(n_samples),
                    'pc_mean': float(class_pc.mean()),
                    'pc_std': float(class_pc.std()),
                    'confidence': float(class_conf.mean()),
                    'difficulty': float(class_diff.mean()),
                    'accuracy': float(class_acc)
                })
            class_stats = sorted(class_stats, key=lambda x: x['pc_mean'])

            # Class-level correlation
            class_corr, class_p = 0, 1.0
            if len(class_stats) >= 3:
                pc_means = [s['pc_mean'] for s in class_stats]
                accuracies = [s['accuracy'] for s in class_stats]
                class_corr, class_p = stats.pearsonr(pc_means, accuracies)
                self.logger.detail(f"Class-level PC{pc_num} vs Accuracy: r={class_corr:.3f} (p={class_p:.4f})")

            # Summary row
            sig = "***" if p_pearson < 0.001 else "**" if p_pearson < 0.01 else "*" if p_pearson < 0.05 else "ns"
            summary_rows.append([
                f"PC{pc_num}",
                f"{pca.explained_variance_ratio_[pc_idx]*100:.1f}%",
                f"{corr_pearson:+.4f}",
                sig,
                f"{corr_diff_pearson:+.4f}",
                f"{fisher_ratio:.3f}",
                f"{corr_correct:+.4f}",
                f"{cohens_d:+.4f}",
                f"{ks_stat:.4f}",
                interp
            ])

            pc_analyses[f'PC{pc_num}'] = {
                'pc_values': pc_values,
                'variance_explained': float(pca.explained_variance_ratio_[pc_idx]),
                'corr_pearson': float(corr_pearson),
                'p_pearson': float(p_pearson),
                'corr_spearman': float(corr_spearman),
                'p_spearman': float(p_spearman),
                'corr_diff_pearson': float(corr_diff_pearson),
                'p_diff_pearson': float(p_diff_pearson),
                'corr_diff_spearman': float(corr_diff_spearman),
                'p_diff_spearman': float(p_diff_spearman),
                'fisher_ratio': float(fisher_ratio),
                'corr_correct': float(corr_correct),
                'p_correct': float(p_correct),
                'mann_whitney_stat': float(mw_stat),
                'mann_whitney_p': float(mw_p),
                'ks_stat': float(ks_stat),
                'ks_p': float(ks_p),
                'cohens_d': float(cohens_d),
                'interpretation': interp,
                'class_corr': float(class_corr),
                'class_p': float(class_p),
                'class_stats': class_stats
            }

        # Print summary table
        self.logger.info("")
        self.logger.table(
            ["PC", "Var%", "r(conf)", "Sig", "r(diff)", "Fisher", "r(corr)", "Cohen d", "KS D", "Interpretation"],
            summary_rows,
            title="MULTI-PC SUMMARY"
        )

        # Identify the strongest difficulty component
        strongest_pc = None
        strongest_corr = 0
        for pc_name, analysis in pc_analyses.items():
            if abs(analysis['corr_pearson']) > abs(strongest_corr) and analysis['p_pearson'] < 0.05:
                strongest_corr = analysis['corr_pearson']
                strongest_pc = pc_name

        self.logger.info("")
        if strongest_pc:
            self.logger.success(f"Strongest difficulty signal: {strongest_pc} (r={strongest_corr:+.4f})")
        else:
            self.logger.warning("No PC showed significant difficulty correlation")

        return {
            'pca_result': pca_result,
            'pca_variance_ratio': pca.explained_variance_ratio_.tolist(),
            'pc_analyses': pc_analyses,
            'strongest_pc': strongest_pc,
            'strongest_corr': float(strongest_corr) if strongest_pc else None
        }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    MULTI-PC VISUALISER (v3 NEW)                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class MultiPCVisualiser:
    """Generate comprehensive visualisations for all PCs.

    Uses a publication-quality style with colorblind-friendly palette,
    consistent typography, and professional layouts suitable for
    dissertation figures and journal submissions.
    """

    # Colorblind-friendly palette (Wong 2011 / Tol bright)
    PALETTE = {
        'blue':    '#4477AA',
        'cyan':    '#66CCEE',
        'green':   '#228833',
        'yellow':  '#CCBB44',
        'red':     '#EE6677',
        'purple':  '#AA3377',
        'grey':    '#BBBBBB',
        'orange':  '#EE8866',
    }
    # Ordered list for cycling through datasets / categories
    DATASET_COLORS = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#AA3377',
                      '#66CCEE', '#EE8866', '#BBBBBB']
    # Correct / Incorrect
    COLOR_CORRECT   = '#228833'
    COLOR_INCORRECT = '#EE6677'
    # Cube / Flat
    COLOR_CUBE = '#4477AA'
    COLOR_FLAT = '#EE6677'

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self._setup_style()

    def _setup_style(self):
        """Apply publication-quality matplotlib style globally."""
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            # Figure
            'figure.facecolor':     'white',
            'figure.dpi':           100,
            'savefig.dpi':          200,
            'savefig.bbox':         'tight',
            'savefig.pad_inches':   0.15,
            # Axes
            'axes.facecolor':       'white',
            'axes.edgecolor':       '#333333',
            'axes.linewidth':       0.8,
            'axes.titlesize':       13,
            'axes.titleweight':     'bold',
            'axes.titlepad':        10,
            'axes.labelsize':       11,
            'axes.labelpad':        6,
            'axes.grid':            True,
            'axes.spines.top':      False,
            'axes.spines.right':    False,
            # Grid
            'grid.alpha':           0.25,
            'grid.linewidth':       0.6,
            # Ticks
            'xtick.labelsize':      9,
            'ytick.labelsize':      9,
            'xtick.direction':      'out',
            'ytick.direction':      'out',
            # Legend
            'legend.fontsize':      9,
            'legend.framealpha':    0.9,
            'legend.edgecolor':     '#cccccc',
            # Font
            'font.family':          'sans-serif',
            'font.size':            10,
            # Lines
            'lines.linewidth':      1.8,
            'lines.markersize':     5,
        })

    def plot_training_history(self, history: Dict, output_dir: Path, model_name: str):
        """Final training curves."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f'{model_name} - Training History', fontsize=14, fontweight='bold')
        epochs = range(1, len(history['train_loss']) + 1)

        axes[0].plot(epochs, history['train_loss'], color=self.COLOR_CUBE, label='Train')
        axes[0].plot(epochs, history['val_loss'], color=self.COLOR_FLAT, label='Val')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].set_title('Loss')
        axes[0].legend()

        axes[1].plot(epochs, history['train_acc'], color=self.COLOR_CUBE, label='Train')
        axes[1].plot(epochs, history['val_acc'], color=self.COLOR_FLAT, label='Val')
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)'); axes[1].set_title('Accuracy')
        axes[1].legend()

        axes[2].plot(epochs, history['lr'], color=self.PALETTE['green'])
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('LR'); axes[2].set_title('Learning Rate')
        axes[2].set_yscale('log')

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_training_final.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v3: Individual PC analysis plots
    # ═══════════════════════════════════════════════════════════════════════

    def plot_individual_pc_analysis(self, results: Dict, multi_pc: Dict,
                                     output_dir: Path, model_name: str):
        """One detailed figure per PC component."""
        pc_analyses = multi_pc.get('pc_analyses', {})
        labels = results['labels']
        confidences = results['confidences']
        correct_mask = results['correct_mask']
        class_names = results['class_names']

        for pc_name, analysis in pc_analyses.items():
            pc_values = analysis['pc_values']
            class_stats = analysis['class_stats']
            pc_num = int(pc_name.replace('PC', ''))

            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            fig.suptitle(
                f'{model_name} - {pc_name} Analysis  '
                f'(var={analysis["variance_explained"]*100:.1f}%, '
                f'r={analysis["corr_pearson"]:+.4f}, '
                f'd={analysis["cohens_d"]:+.3f})',
                fontsize=14, fontweight='bold'
            )

            # v4: get continuous difficulty
            difficulty = results['difficulty']

            # 1. PC vs Difficulty scatter (continuous colour gradient)
            ax = axes[0, 0]
            sc = ax.scatter(pc_values, difficulty, c=difficulty, cmap='RdYlGn_r',
                           alpha=0.2, s=3, vmin=0, vmax=1)
            plt.colorbar(sc, ax=ax, label='Difficulty')
            z = np.polyfit(pc_values, difficulty, 1)
            p_fn = np.poly1d(z)
            x_range = np.linspace(pc_values.min(), pc_values.max(), 100)
            ax.plot(x_range, p_fn(x_range), 'k--', linewidth=2)
            ax.set_xlabel(pc_name); ax.set_ylabel('Difficulty (1-confidence)')
            ax.set_title(f'{pc_name} vs Difficulty (r={analysis["corr_diff_pearson"]:+.4f})')
            ax.grid(True, alpha=0.3)

            # 2. PC distribution: correct vs incorrect
            ax = axes[0, 1]
            ax.hist(pc_values[correct_mask], bins=50, alpha=0.6, label='Correct', density=True, color=self.COLOR_CORRECT)
            if (~correct_mask).sum() > 0:
                ax.hist(pc_values[~correct_mask], bins=50, alpha=0.6, label='Incorrect', density=True, color=self.COLOR_INCORRECT)
            ax.set_xlabel(pc_name); ax.set_ylabel('Density')
            ax.set_title(f'{pc_name} Distribution: Correct vs Incorrect\n(KS D={analysis["ks_stat"]:.4f})')
            ax.legend(); ax.grid(True, alpha=0.3)

            # 3. v4: Per-class mean difficulty vs PC mean (replaces categorical tiers)
            ax = axes[0, 2]
            if class_stats:
                pc_means = [s['pc_mean'] for s in class_stats]
                diff_means = [s['difficulty'] for s in class_stats]
                sc2 = ax.scatter(pc_means, diff_means, s=80,
                                c=diff_means, cmap='RdYlGn_r',
                                edgecolors='black', linewidth=1, vmin=0, vmax=1)
                plt.colorbar(sc2, ax=ax, label='Mean Difficulty')
                # Only annotate if <= 20 classes to avoid overlap
                if len(class_stats) <= 20:
                    for s in class_stats:
                        ax.annotate(s['class'][:10], (s['pc_mean'], s['difficulty']),
                                    fontsize=6, ha='center', va='bottom')
                if len(pc_means) > 1:
                    z2 = np.polyfit(pc_means, diff_means, 1)
                    p_fn2 = np.poly1d(z2)
                    ax.plot([min(pc_means), max(pc_means)],
                            [p_fn2(min(pc_means)), p_fn2(max(pc_means))],
                            'k--', linewidth=2)
            ax.set_xlabel(f'Mean {pc_name}'); ax.set_ylabel('Mean Difficulty')
            ax.set_title(f'Class Difficulty vs {pc_name}\n(Fisher={analysis["fisher_ratio"]:.3f})')
            ax.grid(True, alpha=0.3)

            # 4. Class ranking by this PC (coloured by difficulty)
            #    Limit to top 15 classes by sample count for readability
            ax = axes[1, 0]
            if class_stats:
                display_stats = class_stats
                if len(class_stats) > 15:
                    display_stats = sorted(class_stats, key=lambda x: x['n_samples'], reverse=True)[:15]
                    display_stats = sorted(display_stats, key=lambda x: x['pc_mean'])
                names = [s['class'][:20] for s in display_stats]
                pc_means_plot = [s['pc_mean'] for s in display_stats]
                diff_vals = [s['difficulty'] for s in display_stats]
                cmap_bar = plt.cm.RdYlGn_r
                norm_bar = plt.Normalize(vmin=0, vmax=max(diff_vals) if diff_vals else 1)
                bar_colors = [cmap_bar(norm_bar(d)) for d in diff_vals]
                ax.barh(names, pc_means_plot, color=bar_colors)
                ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
                if len(class_stats) > 15:
                    ax.set_title(f'Top 15 Classes by {pc_name} (colour=difficulty)')
                else:
                    ax.set_title(f'Classes Ranked by {pc_name} (colour=difficulty)')
            ax.set_xlabel(f'Mean {pc_name}')
            ax.grid(True, alpha=0.3, axis='x')

            # 5. Class accuracy vs PC mean
            ax = axes[1, 1]
            if class_stats:
                pc_m = [s['pc_mean'] for s in class_stats]
                accs = [s['accuracy'] * 100 for s in class_stats]
                ax.scatter(pc_m, accs, s=80, c=accs, cmap='RdYlGn', edgecolors='black', linewidth=1)
                # Only annotate if <= 20 classes to avoid overlap
                if len(class_stats) <= 20:
                    for s in class_stats:
                        ax.annotate(s['class'][:10], (s['pc_mean'], s['accuracy']*100),
                                    fontsize=6, ha='center', va='bottom')
                if len(pc_m) > 1:
                    z = np.polyfit(pc_m, accs, 1)
                    p_fn = np.poly1d(z)
                    ax.plot([min(pc_m), max(pc_m)], [p_fn(min(pc_m)), p_fn(max(pc_m))],
                            'k--', linewidth=2)
            ax.set_xlabel(f'Mean {pc_name}'); ax.set_ylabel('Class Accuracy (%)')
            ax.set_title(f'Class Accuracy vs {pc_name} (r={analysis["class_corr"]:.3f})')
            ax.grid(True, alpha=0.3)

            # 6. PC distribution by class (top 8)
            ax = axes[1, 2]
            unique_labels, counts = np.unique(labels, return_counts=True)
            top_indices = np.argsort(counts)[-8:]
            for idx in top_indices:
                mask = labels == idx
                ax.hist(pc_values[mask], bins=40, alpha=0.5, label=class_names[idx][:15], density=True)
            ax.set_xlabel(pc_name); ax.set_ylabel('Density')
            ax.set_title(f'{pc_name} Distribution by Class')
            ax.legend(loc='upper right', fontsize=7)
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            filepath = output_dir / f'{safe}_{pc_name.lower()}_analysis.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v3: Multi-PC summary dashboard
    # ═══════════════════════════════════════════════════════════════════════

    def plot_multi_pc_dashboard(self, results: Dict, multi_pc: Dict,
                                 output_dir: Path, model_name: str):
        """Single dashboard comparing all PCs."""
        pc_analyses = multi_pc.get('pc_analyses', {})
        num_pcs = len(pc_analyses)
        if num_pcs == 0:
            return

        fig = plt.figure(figsize=(20, 20))
        fig.suptitle(f'{model_name} - Multi-PC Difficulty Dashboard (PC1-PC{num_pcs})',
                     fontsize=16, fontweight='bold')

        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

        # 1. Correlation bar chart: each PC vs confidence
        ax = fig.add_subplot(gs[0, 0])
        pc_names = list(pc_analyses.keys())
        corrs = [pc_analyses[k]['corr_pearson'] for k in pc_names]
        p_vals = [pc_analyses[k]['p_pearson'] for k in pc_names]
        bar_colors = [self.COLOR_INCORRECT if c < -0.1 and p < 0.05
                      else self.COLOR_CORRECT if c > 0.1 and p < 0.05
                      else self.PALETTE['grey'] for c, p in zip(corrs, p_vals)]
        bars = ax.bar(pc_names, corrs, color=bar_colors, edgecolor='black')
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.set_ylabel('Pearson r')
        ax.set_title('PC vs Confidence Correlation')
        for bar, c, p in zip(bars, corrs, p_vals):
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{c:+.3f}{sig}', ha='center', va='bottom' if c >= 0 else 'top', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        # 2. Cohen's d bar chart
        ax = fig.add_subplot(gs[0, 1])
        cohens = [pc_analyses[k]['cohens_d'] for k in pc_names]
        bar_colors_d = [self.COLOR_CUBE if abs(d) > 0.2 else self.PALETTE['grey'] for d in cohens]
        bars = ax.bar(pc_names, cohens, color=bar_colors_d, edgecolor='black')
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.axhline(y=0.2, color='blue', linewidth=0.5, linestyle='--', alpha=0.5)
        ax.axhline(y=-0.2, color='blue', linewidth=0.5, linestyle='--', alpha=0.5)
        ax.set_ylabel("Cohen's d")
        ax.set_title("Effect Size (Correct vs Incorrect)")
        for bar, d in zip(bars, cohens):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{d:+.3f}', ha='center', va='bottom' if d >= 0 else 'top', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        # 3. Variance explained
        ax = fig.add_subplot(gs[0, 2])
        var_ratios = multi_pc['pca_variance_ratio']
        cumulative = np.cumsum(var_ratios[:num_pcs]) * 100
        individual = np.array(var_ratios[:num_pcs]) * 100
        ax.bar(pc_names, individual, color=self.COLOR_CUBE, alpha=0.7, label='Individual')
        ax.plot(pc_names, cumulative, 'ro-', linewidth=2, label='Cumulative')
        ax.set_ylabel('Variance Explained (%)')
        ax.set_title('PCA Variance Explained')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # 4. v4: Fisher ratio bar chart
        ax = fig.add_subplot(gs[1, 0])
        fisher_vals = [pc_analyses[k]['fisher_ratio'] for k in pc_names]
        bar_colors_f = [self.PALETTE['orange'] if f > 0.1 else self.PALETTE['grey'] for f in fisher_vals]
        bars = ax.bar(pc_names, fisher_vals, color=bar_colors_f, edgecolor='black')
        ax.set_ylabel('Fisher Ratio')
        ax.set_title('Fisher Ratio (Class Separability)')
        for bar, f in zip(bars, fisher_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{f:.3f}', ha='center', va='bottom', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        # 5. KS statistic bar chart
        ax = fig.add_subplot(gs[1, 1])
        ks_stats = [pc_analyses[k]['ks_stat'] for k in pc_names]
        ks_ps = [pc_analyses[k]['ks_p'] for k in pc_names]
        bar_colors_ks = [self.PALETTE['purple'] if p < 0.05 else self.PALETTE['grey'] for p in ks_ps]
        bars = ax.bar(pc_names, ks_stats, color=bar_colors_ks, edgecolor='black')
        ax.set_ylabel('KS Statistic D')
        ax.set_title('KS Test: Correct vs Incorrect Distributions')
        for bar, d, p in zip(bars, ks_stats, ks_ps):
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{d:.4f} {sig}', ha='center', va='bottom', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 6. PC pair scatter: PC1 vs PC2 coloured by difficulty
        ax = fig.add_subplot(gs[1, 2])
        pca_result = multi_pc['pca_result']
        if pca_result.shape[1] >= 2:
            sc = ax.scatter(pca_result[:, 0], pca_result[:, 1],
                           c=results['difficulty'], cmap='RdYlGn_r', alpha=0.3, s=3)
            plt.colorbar(sc, ax=ax, label='Difficulty')
            ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
            ax.set_title('PC1 vs PC2 (coloured by difficulty)')
            ax.grid(True, alpha=0.3)

        # 7. PC pair scatter: PC1 vs PC2 coloured by correctness
        ax = fig.add_subplot(gs[2, 0])
        if pca_result.shape[1] >= 2:
            colors_corr = np.where(results['correct_mask'], self.COLOR_CORRECT, self.COLOR_INCORRECT)
            ax.scatter(pca_result[:, 0], pca_result[:, 1], c=colors_corr, alpha=0.2, s=3)
            ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
            ax.set_title('PC1 vs PC2 (correct=green, incorrect=red)')
            ax.grid(True, alpha=0.3)

        # 8. Confusion matrix
        ax = fig.add_subplot(gs[2, 1])
        cm = confusion_matrix(results['labels'], results['predictions'])
        cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        class_names = results['class_names']
        if len(class_names) <= 15:
            sns.heatmap(cm_norm, annot=False, cmap='Blues', ax=ax,
                        xticklabels=[c[:8] for c in class_names],
                        yticklabels=[c[:8] for c in class_names])
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=6)
            plt.setp(ax.yaxis.get_majorticklabels(), rotation=0, fontsize=6)
        else:
            sns.heatmap(cm_norm, annot=False, cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_title('Confusion Matrix (Normalised)')

        # 9. Per-class accuracy bars (limit to 15 for readability)
        ax = fig.add_subplot(gs[2, 2])
        if 'PC1' in pc_analyses:
            cs = pc_analyses['PC1']['class_stats']
            sorted_cs = sorted(cs, key=lambda x: x['accuracy'])
            if len(sorted_cs) > 15:
                sorted_cs = sorted_cs[:8] + sorted_cs[-7:]  # worst 8 + best 7
            names = [s['class'][:20] for s in sorted_cs]
            accs = [s['accuracy'] * 100 for s in sorted_cs]
            bar_colors_acc = [self.COLOR_CORRECT if a > 95 else self.COLOR_INCORRECT if a < 80 else self.PALETTE['yellow'] for a in accs]
            ax.barh(names, accs, color=bar_colors_acc)
            ax.axvline(x=90, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Accuracy (%)')
            title = 'Per-Class Accuracy (top/bottom)' if len(cs) > 15 else 'Per-Class Accuracy'
            ax.set_title(title)
            ax.set_xlim(0, 105); ax.grid(True, alpha=0.3, axis='x')

        # 10. Correlation heatmap: PC vs PC
        ax = fig.add_subplot(gs[3, 0])
        if pca_result.shape[1] >= num_pcs:
            pc_corr_matrix = np.corrcoef(pca_result[:, :num_pcs].T)
            sns.heatmap(pc_corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                        xticklabels=pc_names, yticklabels=pc_names, ax=ax,
                        center=0, vmin=-1, vmax=1)
            ax.set_title('PC Inter-correlation')

        # 11. v4: Difficulty spectrum (histogram)
        ax = fig.add_subplot(gs[3, 1])
        ax.hist(results['difficulty'], bins=50, color=self.COLOR_INCORRECT, alpha=0.7, density=True)
        ax.set_xlabel('Difficulty (1 - confidence)')
        ax.set_ylabel('Density')
        ax.set_title('Difficulty Spectrum')
        ax.axvline(x=results['difficulty'].mean(), color='black', linestyle='--',
                   label=f'Mean={results["difficulty"].mean():.3f}')
        ax.legend(); ax.grid(True, alpha=0.3)

        # 12. v4: Per-class mean difficulty bar chart (limit to 15 for readability)
        ax = fig.add_subplot(gs[3, 2])
        if 'PC1' in pc_analyses:
            cs = pc_analyses['PC1']['class_stats']
            sorted_cs = sorted(cs, key=lambda x: x['difficulty'], reverse=True)
            if len(sorted_cs) > 15:
                sorted_cs = sorted_cs[:15]  # top 15 hardest
            names = [s['class'][:20] for s in sorted_cs]
            diffs = [s['difficulty'] for s in sorted_cs]
            cmap_d = plt.cm.RdYlGn_r
            norm_d = plt.Normalize(vmin=0, vmax=max(diffs) if diffs else 1)
            bar_colors_d2 = [cmap_d(norm_d(d)) for d in diffs]
            ax.barh(names, diffs, color=bar_colors_d2)
            ax.set_xlabel('Mean Difficulty')
            title = 'Top 15 Hardest Classes' if len(cs) > 15 else 'Per-Class Mean Difficulty'
            ax.set_title(title)
            ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_multi_pc_dashboard.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v3: Model comparison
    # ═══════════════════════════════════════════════════════════════════════

    def plot_model_comparison(self, cube_results: Dict, flat_results: Dict,
                               cube_multi_pc: Dict, flat_multi_pc: Dict,
                               output_dir: Path):
        """Compare Cube vs Flat across all PCs."""
        cube_pcs = cube_multi_pc.get('pc_analyses', {})
        flat_pcs = flat_multi_pc.get('pc_analyses', {})

        num_pcs = len(cube_pcs)
        if num_pcs == 0:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Model Comparison: Cube (4x4x4) vs Flat (64) - Multi-PC',
                     fontsize=14, fontweight='bold')

        pc_names = list(cube_pcs.keys())

        # 1. Accuracy comparison
        ax = axes[0, 0]
        models = ['Cube (4x4x4)', 'Flat (64)']
        accuracies = [cube_results['accuracy'] * 100, flat_results['accuracy'] * 100]
        bars = ax.bar(models, accuracies, color=[self.COLOR_CUBE, self.COLOR_FLAT], edgecolor='black')
        ax.set_ylabel('Test Accuracy (%)'); ax.set_title('Test Accuracy')
        ax.set_ylim(0, 105)
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.2f}%', ha='center', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # 2. F1 comparison
        ax = axes[0, 1]
        f1s = [cube_results['f1'] * 100, flat_results['f1'] * 100]
        bars = ax.bar(models, f1s, color=[self.COLOR_CUBE, self.COLOR_FLAT], edgecolor='black')
        ax.set_ylabel('Weighted F1 (%)'); ax.set_title('Weighted F1 Score')
        ax.set_ylim(0, 105)
        for bar, f in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{f:.2f}%', ha='center', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # 3. PC correlations comparison (grouped bar)
        ax = axes[0, 2]
        x = np.arange(num_pcs)
        width = 0.35
        cube_corrs = [cube_pcs[k]['corr_pearson'] for k in pc_names]
        flat_corrs = [flat_pcs.get(k, {}).get('corr_pearson', 0) for k in pc_names]
        ax.bar(x - width/2, cube_corrs, width, label='Cube', color=self.COLOR_CUBE, edgecolor='black')
        ax.bar(x + width/2, flat_corrs, width, label='Flat', color=self.COLOR_FLAT, edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.set_ylabel('Pearson r'); ax.set_title('PC-Confidence Correlation')
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.legend(); ax.grid(True, alpha=0.3, axis='y')

        # 4. Cohen's d comparison
        ax = axes[1, 0]
        cube_ds = [cube_pcs[k]['cohens_d'] for k in pc_names]
        flat_ds = [flat_pcs.get(k, {}).get('cohens_d', 0) for k in pc_names]
        ax.bar(x - width/2, cube_ds, width, label='Cube', color=self.COLOR_CUBE, edgecolor='black')
        ax.bar(x + width/2, flat_ds, width, label='Flat', color=self.COLOR_FLAT, edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.set_ylabel("Cohen's d"); ax.set_title('Effect Size Comparison')
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.legend(); ax.grid(True, alpha=0.3, axis='y')

        # 5. Cube PC1 vs Confidence
        ax = axes[1, 1]
        if 'PC1' in cube_pcs:
            pc1 = cube_pcs['PC1']['pc_values']
            conf = cube_results['confidences']
            ax.scatter(pc1, conf, alpha=0.2, s=3, c=self.COLOR_CUBE)
            z = np.polyfit(pc1, conf, 1)
            p_fn = np.poly1d(z)
            ax.plot([pc1.min(), pc1.max()], [p_fn(pc1.min()), p_fn(pc1.max())], 'k--', linewidth=2)
        ax.set_xlabel('PC1'); ax.set_ylabel('Confidence')
        ax.set_title(f'Cube: PC1 vs Confidence (r={cube_pcs.get("PC1", {}).get("corr_pearson", 0):+.3f})')
        ax.grid(True, alpha=0.3)

        # 6. Flat PC1 vs Confidence
        ax = axes[1, 2]
        if 'PC1' in flat_pcs:
            pc1 = flat_pcs['PC1']['pc_values']
            conf = flat_results['confidences']
            ax.scatter(pc1, conf, alpha=0.2, s=3, c=self.COLOR_FLAT)
            z = np.polyfit(pc1, conf, 1)
            p_fn = np.poly1d(z)
            ax.plot([pc1.min(), pc1.max()], [p_fn(pc1.min()), p_fn(pc1.max())], 'k--', linewidth=2)
        ax.set_xlabel('PC1'); ax.set_ylabel('Confidence')
        ax.set_title(f'Flat: PC1 vs Confidence (r={flat_pcs.get("PC1", {}).get("corr_pearson", 0):+.3f})')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = output_dir / 'model_comparison_multi_pc.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v3: PC-pair interaction plots
    # ═══════════════════════════════════════════════════════════════════════

    def plot_pc_pairs(self, results: Dict, multi_pc: Dict,
                      output_dir: Path, model_name: str):
        """Scatter matrix of PC pairs coloured by confidence."""
        pc_analyses = multi_pc.get('pc_analyses', {})
        pca_result = multi_pc.get('pca_result')
        num_pcs = len(pc_analyses)
        if num_pcs < 2 or pca_result is None:
            return

        num_pcs = min(num_pcs, 5)
        fig, axes = plt.subplots(num_pcs, num_pcs, figsize=(4 * num_pcs, 4 * num_pcs))
        fig.suptitle(f'{model_name} - PC Pair Interactions', fontsize=16, fontweight='bold')

        confidences = results['confidences']
        pc_names = [f'PC{i+1}' for i in range(num_pcs)]

        for i in range(num_pcs):
            for j in range(num_pcs):
                ax = axes[i][j] if num_pcs > 1 else axes
                if i == j:
                    # Diagonal: histogram
                    ax.hist(pca_result[:, i], bins=50, color=self.COLOR_CUBE, alpha=0.7, density=True)
                    ax.set_title(f'{pc_names[i]}')
                else:
                    # Off-diagonal: scatter
                    sc = ax.scatter(pca_result[:, j], pca_result[:, i],
                                   c=confidences, cmap='RdYlGn', alpha=0.15, s=1)
                    # Correlation text
                    r, _ = stats.pearsonr(pca_result[:, j], pca_result[:, i])
                    ax.text(0.05, 0.95, f'r={r:.3f}', transform=ax.transAxes,
                            fontsize=8, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

                if i == num_pcs - 1:
                    ax.set_xlabel(pc_names[j])
                if j == 0:
                    ax.set_ylabel(pc_names[i])

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_pc_pairs.png'
        plt.savefig(filepath, dpi=120, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v3: Results summary image
    # ═══════════════════════════════════════════════════════════════════════

    def plot_results_summary(self, cube_results: Dict, flat_results: Dict,
                              cube_multi_pc: Dict, flat_multi_pc: Dict,
                              output_dir: Path):
        """Single-page results summary suitable for a report."""
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle('Cube Bottleneck Experiment v4 - Results Summary',
                     fontsize=15, fontweight='bold')
        gs = fig.add_gridspec(2, 4, hspace=0.4, wspace=0.35)

        cube_pcs = cube_multi_pc.get('pc_analyses', {})
        flat_pcs = flat_multi_pc.get('pc_analyses', {})
        pc_names = list(cube_pcs.keys())
        num_pcs = len(pc_names)

        # 1. Test metrics comparison
        ax = fig.add_subplot(gs[0, 0])
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
        cube_vals = [cube_results['accuracy']*100, cube_results['precision']*100,
                     cube_results['recall']*100, cube_results['f1']*100]
        flat_vals = [flat_results['accuracy']*100, flat_results['precision']*100,
                     flat_results['recall']*100, flat_results['f1']*100]
        x = np.arange(len(metrics))
        ax.bar(x - 0.2, cube_vals, 0.35, label='Cube', color=self.COLOR_CUBE)
        ax.bar(x + 0.2, flat_vals, 0.35, label='Flat', color=self.COLOR_FLAT)
        ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
        ax.set_ylabel('%'); ax.set_title('Test Metrics'); ax.legend(fontsize=8)
        ax.set_ylim(0, 105); ax.grid(True, alpha=0.3, axis='y')

        # 2. Multi-PC correlation comparison
        ax = fig.add_subplot(gs[0, 1:3])
        if num_pcs > 0:
            x = np.arange(num_pcs)
            w = 0.35
            c_corrs = [cube_pcs[k]['corr_pearson'] for k in pc_names]
            f_corrs = [flat_pcs.get(k, {}).get('corr_pearson', 0) for k in pc_names]
            ax.bar(x - w/2, c_corrs, w, label='Cube', color=self.COLOR_CUBE, edgecolor='black')
            ax.bar(x + w/2, f_corrs, w, label='Flat', color=self.COLOR_FLAT, edgecolor='black')
            ax.set_xticks(x); ax.set_xticklabels(pc_names)
            ax.axhline(y=0, color='gray', linewidth=0.8)
            # Significance markers
            for idx, k in enumerate(pc_names):
                p = cube_pcs[k]['p_pearson']
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
                ax.text(idx - w/2, c_corrs[idx], sig, ha='center',
                        va='bottom' if c_corrs[idx] >= 0 else 'top', fontsize=9, color='blue')
            ax.set_ylabel('Pearson r'); ax.set_title('PC-Confidence Correlation (Cube vs Flat)')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

        # 3. Key findings text
        ax = fig.add_subplot(gs[0, 3])
        ax.axis('off')
        findings = []
        findings.append("KEY FINDINGS")
        findings.append("-" * 25)
        acc_diff = cube_results['accuracy']*100 - flat_results['accuracy']*100
        if acc_diff > 0:
            findings.append(f"Cube > Flat: +{acc_diff:.2f}%")
        else:
            findings.append(f"Flat > Cube: +{-acc_diff:.2f}%")
        findings.append("")
        strongest = cube_multi_pc.get('strongest_pc', None)
        if strongest:
            findings.append(f"Best difficulty PC: {strongest}")
            findings.append(f"  r = {cube_multi_pc['strongest_corr']:+.4f}")
        else:
            findings.append("No significant")
            findings.append("difficulty signal")
        findings.append("")
        for k in pc_names[:3]:
            p = cube_pcs[k]['p_pearson']
            r = cube_pcs[k]['corr_pearson']
            sig = 'Yes' if p < 0.05 else 'No'
            findings.append(f"{k}: r={r:+.3f} sig={sig}")
        text = '\n'.join(findings)
        ax.text(0.1, 0.95, text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        # 4. Cube PC1 vs Confidence
        ax = fig.add_subplot(gs[1, 0:2])
        if 'PC1' in cube_pcs:
            pc1 = cube_pcs['PC1']['pc_values']
            conf = cube_results['confidences']
            correct = cube_results['correct_mask']
            colors_arr = np.where(correct, self.COLOR_CORRECT, self.COLOR_INCORRECT)
            ax.scatter(pc1, conf, c=colors_arr, alpha=0.15, s=3)
            z = np.polyfit(pc1, conf, 1)
            p_fn = np.poly1d(z)
            x_range = np.linspace(pc1.min(), pc1.max(), 100)
            ax.plot(x_range, p_fn(x_range), 'k--', linewidth=2, label='Trend')
            ax.set_xlabel('PC1'); ax.set_ylabel('Confidence')
            r_val = cube_pcs['PC1']['corr_pearson']
            ax.set_title(f'Cube: PC1 vs Confidence (r={r_val:+.4f})')
            ax.legend(['Trend', 'Correct', 'Incorrect'], markerscale=3)
            ax.grid(True, alpha=0.3)

        # 5. Effect sizes
        ax = fig.add_subplot(gs[1, 2:4])
        if num_pcs > 0:
            x = np.arange(num_pcs)
            w = 0.35
            c_d = [cube_pcs[k]['cohens_d'] for k in pc_names]
            f_d = [flat_pcs.get(k, {}).get('cohens_d', 0) for k in pc_names]
            ax.bar(x - w/2, c_d, w, label='Cube', color=self.COLOR_CUBE, edgecolor='black')
            ax.bar(x + w/2, f_d, w, label='Flat', color=self.COLOR_FLAT, edgecolor='black')
            ax.set_xticks(x); ax.set_xticklabels(pc_names)
            ax.axhline(y=0, color='gray', linewidth=0.8)
            ax.axhline(y=0.2, color='blue', linewidth=0.5, linestyle='--', alpha=0.5)
            ax.axhline(y=-0.2, color='blue', linewidth=0.5, linestyle='--', alpha=0.5)
            ax.set_ylabel("Cohen's d"); ax.set_title("Effect Size: Correct vs Incorrect")
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        filepath = output_dir / 'results_summary.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v4+: Standalone individual figures (one plot per image)
    # ═══════════════════════════════════════════════════════════════════════

    def plot_key_individual_figures(self, results: Dict, multi_pc: Dict,
                                     output_dir: Path, model_name: str):
        """Save the most important plots as standalone high-res individual images.

        Each figure is a single clean plot sized for dissertation/paper inclusion.
        Saved into a 'figures/' subdirectory.
        """
        fig_dir = output_dir / 'figures'
        fig_dir.mkdir(exist_ok=True)
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        class_names = results['class_names']
        n_classes = len(class_names)

        # ── 1. Confusion Matrix ──────────────────────────────────────────
        cm = confusion_matrix(results['labels'], results['predictions'])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        size = max(6, min(14, n_classes * 0.3))
        fig, ax = plt.subplots(figsize=(size, size))
        annot = n_classes <= 20
        if n_classes <= 25:
            sns.heatmap(cm_norm, annot=annot, fmt='.2f' if annot else '',
                        cmap='Blues', ax=ax, square=True, cbar_kws={'shrink': 0.8},
                        xticklabels=[c[:12] for c in class_names],
                        yticklabels=[c[:12] for c in class_names])
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=8)
            plt.setp(ax.yaxis.get_majorticklabels(), rotation=0, fontsize=8)
        else:
            sns.heatmap(cm_norm, annot=False, cmap='Blues', ax=ax, square=True,
                        cbar_kws={'shrink': 0.8})
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(f'{model_name}\nConfusion Matrix (Normalised)', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(fig_dir / f'{safe}_confusion_matrix.png', bbox_inches='tight')
        plt.close()

        # ── 2. PC1 vs Difficulty (the key finding) ───────────────────────
        pc_analyses = multi_pc.get('pc_analyses', {})
        if 'PC1' in pc_analyses:
            analysis = pc_analyses['PC1']
            pc_vals = analysis['pc_values']
            difficulty = results['difficulty']

            fig, ax = plt.subplots(figsize=(8, 6))
            sc = ax.scatter(pc_vals, difficulty, c=difficulty, cmap='RdYlGn_r',
                            alpha=0.3, s=5, vmin=0, vmax=1, rasterized=True)
            plt.colorbar(sc, ax=ax, label='Difficulty (1 − confidence)', shrink=0.85)
            z = np.polyfit(pc_vals, difficulty, 1)
            p_fn = np.poly1d(z)
            x_range = np.linspace(pc_vals.min(), pc_vals.max(), 100)
            ax.plot(x_range, p_fn(x_range), 'k--', linewidth=2.5,
                    label=f'Linear fit (r = {analysis["corr_diff_pearson"]:+.4f})')
            ax.set_xlabel('PC1 Value', fontsize=12)
            ax.set_ylabel('Difficulty (1 − confidence)', fontsize=12)
            ax.set_title(f'{model_name}\nPC1 vs Sample Difficulty', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            plt.tight_layout()
            plt.savefig(fig_dir / f'{safe}_pc1_vs_difficulty.png', bbox_inches='tight')
            plt.close()

        # ── 3. Per-class Accuracy Bar Chart ──────────────────────────────
        if 'PC1' in pc_analyses:
            cs = pc_analyses['PC1']['class_stats']
            sorted_cs = sorted(cs, key=lambda x: x['accuracy'])
            if len(sorted_cs) > 20:
                # Show worst 10 + best 10
                sorted_cs = sorted_cs[:10] + sorted_cs[-10:]
                title_suffix = ' (Bottom 10 + Top 10)'
            else:
                title_suffix = ''

            fig, ax = plt.subplots(figsize=(8, max(5, len(sorted_cs) * 0.35)))
            names = [s['class'][:25] for s in sorted_cs]
            accs = [s['accuracy'] * 100 for s in sorted_cs]
            bar_colors = [self.COLOR_CORRECT if a >= 90 else self.COLOR_INCORRECT if a < 75
                          else self.PALETTE['yellow'] for a in accs]
            ax.barh(names, accs, color=bar_colors, edgecolor='#444444', linewidth=0.5)
            ax.axvline(x=90, color='gray', linestyle='--', alpha=0.6, label='90% threshold')
            ax.set_xlabel('Accuracy (%)', fontsize=12)
            ax.set_xlim(0, 105)
            ax.set_title(f'{model_name}\nPer-Class Accuracy{title_suffix}',
                         fontsize=13, fontweight='bold')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig(fig_dir / f'{safe}_per_class_accuracy.png', bbox_inches='tight')
            plt.close()

        # ── 4. Difficulty Distribution ────────────────────────────────────
        difficulty = results['difficulty']
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(difficulty, bins=60, color=self.PALETTE['blue'], alpha=0.7,
                density=True, edgecolor='white', linewidth=0.3)
        ax.axvline(x=difficulty.mean(), color='black', linestyle='--', linewidth=2,
                   label=f'Mean = {difficulty.mean():.4f}')
        ax.axvline(x=np.median(difficulty), color=self.PALETTE['orange'], linestyle=':',
                   linewidth=2, label=f'Median = {np.median(difficulty):.4f}')
        ax.set_xlabel('Difficulty (1 − confidence)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'{model_name}\nDifficulty Distribution (n={len(difficulty):,})',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(fig_dir / f'{safe}_difficulty_distribution.png', bbox_inches='tight')
        plt.close()

        # ── 5. Cohen's d Effect Size per PC ──────────────────────────────
        if pc_analyses:
            pc_names = list(pc_analyses.keys())
            cohens_ds = [pc_analyses[p]['cohens_d'] for p in pc_names]
            fisher_rs = [pc_analyses[p]['fisher_ratio'] for p in pc_names]

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            # Cohen's d
            ax = axes[0]
            colors_d = [self.COLOR_CORRECT if abs(d) >= 0.5 else self.PALETTE['yellow']
                        if abs(d) >= 0.2 else self.PALETTE['grey'] for d in cohens_ds]
            ax.bar(pc_names, cohens_ds, color=colors_d, edgecolor='#444444', linewidth=0.5)
            ax.axhline(y=0, color='gray', linewidth=0.8)
            ax.axhline(y=0.5, color='black', linestyle=':', alpha=0.4, label='|d|=0.5 (medium)')
            ax.axhline(y=-0.5, color='black', linestyle=':', alpha=0.4)
            ax.set_ylabel("Cohen's d", fontsize=12)
            ax.set_title("Effect Size: Correct vs Incorrect", fontsize=13, fontweight='bold')
            ax.legend(fontsize=9)

            # Fisher ratio
            ax = axes[1]
            colors_f = [self.COLOR_CORRECT if f >= 1.0 else self.PALETTE['yellow']
                        if f >= 0.5 else self.PALETTE['grey'] for f in fisher_rs]
            ax.bar(pc_names, fisher_rs, color=colors_f, edgecolor='#444444', linewidth=0.5)
            ax.set_ylabel('Fisher Ratio', fontsize=12)
            ax.set_title('Class Separability per PC', fontsize=13, fontweight='bold')

            fig.suptitle(f'{model_name}', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(fig_dir / f'{safe}_effect_sizes.png', bbox_inches='tight')
            plt.close()

        self.logger.success(f"Saved standalone figures to {fig_dir}")

    def plot_model_comparison_individual(self, cube_results: Dict, flat_results: Dict,
                                          cube_multi_pc: Dict, flat_multi_pc: Dict,
                                          output_dir: Path):
        """Standalone Cube vs Flat comparison figure."""
        fig_dir = output_dir / 'figures'
        fig_dir.mkdir(exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Panel 1: Metrics comparison
        ax = axes[0]
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
        cube_vals = [cube_results['accuracy']*100, cube_results['precision']*100,
                     cube_results['recall']*100, cube_results['f1']*100]
        flat_vals = [flat_results['accuracy']*100, flat_results['precision']*100,
                     flat_results['recall']*100, flat_results['f1']*100]
        x = np.arange(len(metrics))
        w = 0.35
        ax.bar(x - w/2, cube_vals, w, label='Cube (4×4×4)', color=self.COLOR_CUBE, edgecolor='black')
        ax.bar(x + w/2, flat_vals, w, label='Flat (64)', color=self.COLOR_FLAT, edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=11)
        ax.set_ylabel('Score (%)', fontsize=12)
        ax.set_ylim(0, 105)
        ax.set_title('Classification Metrics', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        # Value labels
        for bar, val in zip(ax.patches, cube_vals + flat_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', fontsize=8, fontweight='bold')

        # Panel 2: Difficulty comparison
        ax = axes[1]
        parts = ax.violinplot([cube_results['difficulty'], flat_results['difficulty']],
                               positions=[0, 1], showmeans=True, showmedians=True,
                               showextrema=False)
        for i, body in enumerate(parts['bodies']):
            body.set_facecolor(self.COLOR_CUBE if i == 0 else self.COLOR_FLAT)
            body.set_alpha(0.7)
        parts['cmeans'].set_color('black')
        parts['cmedians'].set_color('#333333')
        parts['cmedians'].set_linestyle('--')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Cube (4×4×4)', 'Flat (64)'], fontsize=11)
        ax.set_ylabel('Difficulty (1 − confidence)', fontsize=12)
        ax.set_title('Difficulty Distribution', fontsize=13, fontweight='bold')
        # Mean annotations
        for i, (res, name) in enumerate([(cube_results, 'Cube'), (flat_results, 'Flat')]):
            mu = res['difficulty'].mean()
            ax.text(i, mu + 0.02, f'μ={mu:.4f}', ha='center', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(fig_dir / 'cube_vs_flat_comparison.png', bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {fig_dir / 'cube_vs_flat_comparison.png'}")

    # ═══════════════════════════════════════════════════════════════════════
    # v4+: Enhanced analysis plots
    # ═══════════════════════════════════════════════════════════════════════

    def plot_pc_violins(self, results: Dict, multi_pc: Dict,
                        output_dir: Path, model_name: str):
        """Violin plots: PC value distributions split by correct/incorrect.

        Provides a richer view of distribution shape than histograms.
        """
        pc_analyses = multi_pc.get('pc_analyses', {})
        num_pcs = len(pc_analyses)
        if num_pcs == 0:
            return

        correct_mask = results['correct_mask']
        fig, axes = plt.subplots(1, num_pcs, figsize=(4 * num_pcs, 5))
        fig.suptitle(f'{model_name} — PC Distributions by Correctness',
                     fontsize=14, fontweight='bold')
        if num_pcs == 1:
            axes = [axes]

        for idx, (pc_name, analysis) in enumerate(pc_analyses.items()):
            ax = axes[idx]
            pc_vals = analysis['pc_values']
            correct_vals = pc_vals[correct_mask]
            incorrect_vals = pc_vals[~correct_mask]
            # Guard against empty arrays (e.g. 100% accuracy)
            if len(incorrect_vals) == 0:
                incorrect_vals = np.array([0.0])
            data = [correct_vals, incorrect_vals]
            parts = ax.violinplot(data, positions=[0, 1], showmeans=True,
                                  showmedians=True, showextrema=False)
            # Color the violins
            for i, body in enumerate(parts['bodies']):
                body.set_facecolor(self.COLOR_CORRECT if i == 0 else self.COLOR_INCORRECT)
                body.set_alpha(0.7)
            parts['cmeans'].set_color('black')
            parts['cmedians'].set_color('#333333')
            parts['cmedians'].set_linestyle('--')

            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Correct', 'Incorrect'])
            ax.set_ylabel(pc_name)
            var_pct = analysis['variance_explained'] * 100
            d = analysis['cohens_d']
            ax.set_title(f'{pc_name} (var={var_pct:.1f}%, d={d:+.2f})')

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_pc_violins.png'
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_difficulty_landscape(self, results: Dict, multi_pc: Dict,
                                   output_dir: Path, model_name: str):
        """2D density landscape of PC1 vs PC2, with difficulty contours.

        Shows where easy vs hard samples cluster in the compressed space.
        """
        pca_result = multi_pc.get('pca_result')
        if pca_result is None or pca_result.shape[1] < 2:
            return

        difficulty = results['difficulty']

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        fig.suptitle(f'{model_name} — Difficulty Landscape in Bottleneck Space',
                     fontsize=14, fontweight='bold')

        # Panel 1: Scatter coloured by difficulty with KDE contours
        ax = axes[0]
        sc = ax.scatter(pca_result[:, 0], pca_result[:, 1],
                        c=difficulty, cmap='RdYlGn_r', alpha=0.25, s=2,
                        vmin=0, vmax=1, rasterized=True)
        plt.colorbar(sc, ax=ax, label='Difficulty', shrink=0.85)
        # Add KDE contours
        try:
            from scipy.stats import gaussian_kde
            xy = np.vstack([pca_result[:, 0], pca_result[:, 1]])
            # Subsample for speed if > 20k points
            if xy.shape[1] > 20000:
                idx = np.random.choice(xy.shape[1], 20000, replace=False)
                xy_sub = xy[:, idx]
            else:
                xy_sub = xy
            kde = gaussian_kde(xy_sub)
            xmin, xmax = pca_result[:, 0].min(), pca_result[:, 0].max()
            ymin, ymax = pca_result[:, 1].min(), pca_result[:, 1].max()
            xx, yy = np.mgrid[xmin:xmax:80j, ymin:ymax:80j]
            zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
            ax.contour(xx, yy, zz, levels=6, colors='black', alpha=0.4, linewidths=0.7)
        except Exception:
            pass  # Skip contours if KDE fails
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
        ax.set_title('Difficulty Gradient + Density Contours')

        # Panel 2: Hexbin density
        ax = axes[1]
        hb = ax.hexbin(pca_result[:, 0], pca_result[:, 1], C=difficulty,
                        gridsize=40, cmap='RdYlGn_r', reduce_C_function=np.mean,
                        mincnt=3)
        plt.colorbar(hb, ax=ax, label='Mean Difficulty', shrink=0.85)
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
        ax.set_title('Hexbin Mean Difficulty')

        # Panel 3: Correct vs Incorrect regions
        ax = axes[2]
        correct_mask = results['correct_mask']
        ax.scatter(pca_result[correct_mask, 0], pca_result[correct_mask, 1],
                   c=self.COLOR_CORRECT, alpha=0.15, s=2, label='Correct', rasterized=True)
        ax.scatter(pca_result[~correct_mask, 0], pca_result[~correct_mask, 1],
                   c=self.COLOR_INCORRECT, alpha=0.3, s=3, label='Incorrect', rasterized=True)
        ax.legend(markerscale=5, loc='upper right')
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
        ax.set_title('Correct vs Incorrect in PC Space')

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_difficulty_landscape.png'
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_bottleneck_tsne(self, results: Dict, output_dir: Path, model_name: str):
        """t-SNE of bottleneck activations coloured by difficulty and by class.

        Reveals cluster structure in the compressed representation.
        """
        bottlenecks = results.get('bottlenecks')
        if bottlenecks is None:
            return

        self.logger.info(f"Computing t-SNE for {model_name} (may take ~30s)...")

        # Subsample for speed
        n = bottlenecks.shape[0]
        max_samples = 8000
        if n > max_samples:
            idx = np.random.choice(n, max_samples, replace=False)
            bn_sub = bottlenecks[idx]
            diff_sub = results['difficulty'][idx]
            labels_sub = results['labels'][idx]
            correct_sub = results['correct_mask'][idx]
        else:
            bn_sub = bottlenecks
            diff_sub = results['difficulty']
            labels_sub = results['labels']
            correct_sub = results['correct_mask']

        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, perplexity=self.config.tsne_perplexity,
                     random_state=self.config.random_seed, max_iter=800)
        emb = tsne.fit_transform(bn_sub)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        fig.suptitle(f'{model_name} — t-SNE of Bottleneck Activations',
                     fontsize=14, fontweight='bold')

        # Panel 1: coloured by difficulty
        ax = axes[0]
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=diff_sub, cmap='RdYlGn_r',
                        alpha=0.5, s=4, vmin=0, vmax=1, rasterized=True)
        plt.colorbar(sc, ax=ax, label='Difficulty', shrink=0.85)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
        ax.set_title('Coloured by Difficulty')

        # Panel 2: coloured by class (top 10 by count)
        ax = axes[1]
        class_names = results['class_names']
        unique_labels, counts = np.unique(labels_sub, return_counts=True)
        top_k = min(10, len(unique_labels))
        top_indices = np.argsort(counts)[-top_k:]
        colors_cycle = self.DATASET_COLORS
        for rank, li in enumerate(top_indices):
            mask = labels_sub == li
            cname = class_names[li] if li < len(class_names) else str(li)
            ax.scatter(emb[mask, 0], emb[mask, 1], s=4, alpha=0.5,
                       color=colors_cycle[rank % len(colors_cycle)],
                       label=cname[:15], rasterized=True)
        ax.legend(fontsize=7, markerscale=3, loc='best', ncol=2 if top_k > 5 else 1)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
        ax.set_title(f'Coloured by Class (top {top_k})')

        # Panel 3: coloured by correctness
        ax = axes[2]
        ax.scatter(emb[correct_sub, 0], emb[correct_sub, 1],
                   c=self.COLOR_CORRECT, alpha=0.4, s=4, label='Correct', rasterized=True)
        ax.scatter(emb[~correct_sub, 0], emb[~correct_sub, 1],
                   c=self.COLOR_INCORRECT, alpha=0.6, s=5, label='Incorrect', rasterized=True)
        ax.legend(markerscale=4)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
        ax.set_title('Correct vs Incorrect')

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_tsne_bottleneck.png'
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # ═══════════════════════════════════════════════════════════════════════
    # v4: Cross-dataset comparison plots
    # ═══════════════════════════════════════════════════════════════════════

    def plot_cross_dataset_radar(self, all_dataset_results: Dict[str, Dict],
                                  output_dir: Path):
        """Radar (spider) chart comparing key metrics across all datasets.

        Axes: Accuracy, F1, |strongest PC r|, Fisher ratio (PC1), 1-mean_difficulty.
        """
        ds_names = list(all_dataset_results.keys())
        n_ds = len(ds_names)
        if n_ds == 0:
            return

        # Define radar axes
        metric_labels = ['Accuracy', 'F1 Score', '|Best PC r|',
                         'Fisher (PC1)', 'Easiness']
        n_metrics = len(metric_labels)

        # Compute raw values per dataset
        raw = np.zeros((n_ds, n_metrics))
        for i, d in enumerate(ds_names):
            r = all_dataset_results[d]
            mpc = r.get('cube_multi_pc', {})
            raw[i, 0] = r['cube_results']['accuracy']
            raw[i, 1] = r['cube_results']['f1']
            raw[i, 2] = abs(mpc.get('strongest_corr', 0) or 0)
            pc1_fisher = mpc.get('pc_analyses', {}).get('PC1', {}).get('fisher_ratio', 0)
            raw[i, 3] = pc1_fisher
            raw[i, 4] = 1.0 - r['cube_results']['difficulty'].mean()

        # Normalise each metric to [0, 1] for radar
        normed = np.zeros_like(raw)
        for j in range(n_metrics):
            col = raw[:, j]
            mn, mx = col.min(), col.max()
            if mx - mn > 1e-9:
                normed[:, j] = (col - mn) / (mx - mn)
            else:
                normed[:, j] = 1.0

        # Radar chart
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles += angles[:1]  # close polygon

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        fig.suptitle('Cross-Dataset Performance Radar (Cube Models)',
                     fontsize=14, fontweight='bold', y=1.02)

        for i, d in enumerate(ds_names):
            values = normed[i].tolist() + [normed[i, 0]]
            color = self.DATASET_COLORS[i % len(self.DATASET_COLORS)]
            ax.plot(angles, values, 'o-', linewidth=2, color=color, label=d.upper())
            ax.fill(angles, values, alpha=0.1, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=8)
        ax.legend(loc='lower right', bbox_to_anchor=(1.25, -0.05), fontsize=9)

        filepath = output_dir / 'cross_dataset_radar.png'
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_cross_dataset_violins(self, all_dataset_results: Dict[str, Dict],
                                    output_dir: Path):
        """Violin comparison of difficulty distributions across all datasets."""
        ds_names = list(all_dataset_results.keys())
        n_ds = len(ds_names)
        if n_ds == 0:
            return

        fig, ax = plt.subplots(figsize=(max(8, 3 * n_ds), 6))
        fig.suptitle('Difficulty Distribution Comparison (Cube Models)',
                     fontsize=14, fontweight='bold')

        data = []
        positions = []
        for i, d in enumerate(ds_names):
            diff = all_dataset_results[d]['cube_results']['difficulty']
            data.append(diff)
            positions.append(i)

        parts = ax.violinplot(data, positions=positions, showmeans=True,
                               showmedians=True, showextrema=False)
        for i, body in enumerate(parts['bodies']):
            body.set_facecolor(self.DATASET_COLORS[i % len(self.DATASET_COLORS)])
            body.set_alpha(0.7)
        parts['cmeans'].set_color('black')
        parts['cmedians'].set_color('#333333')
        parts['cmedians'].set_linestyle('--')

        # Overlay swarm-like jittered points (subsampled)
        for i, d in enumerate(ds_names):
            diff = all_dataset_results[d]['cube_results']['difficulty']
            n_show = min(300, len(diff))
            sub = np.random.choice(diff, n_show, replace=False)
            jitter = np.random.normal(0, 0.04, size=n_show)
            ax.scatter(i + jitter, sub, s=2, alpha=0.15,
                       color=self.DATASET_COLORS[i % len(self.DATASET_COLORS)])

        ax.set_xticks(positions)
        ax.set_xticklabels([d.upper() for d in ds_names], rotation=30, ha='right')
        ax.set_ylabel('Difficulty (1 − confidence)')
        ax.set_title('Per-Dataset Difficulty Distributions')

        # Add mean annotations
        for i, d in enumerate(ds_names):
            diff = all_dataset_results[d]['cube_results']['difficulty']
            ax.text(i, diff.mean() + 0.02, f'μ={diff.mean():.3f}',
                    ha='center', fontsize=9, fontweight='bold')

        plt.tight_layout()
        filepath = output_dir / 'cross_dataset_difficulty_violins.png'
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_cross_dataset_accuracy(self, all_dataset_results: Dict[str, Dict],
                                     output_dir: Path):
        """Bar chart comparing Cube vs Flat accuracy across all datasets."""
        ds_names = list(all_dataset_results.keys())
        n_ds = len(ds_names)
        if n_ds == 0:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cross-Dataset Accuracy Comparison', fontsize=14, fontweight='bold')

        x = np.arange(n_ds)
        width = 0.35
        cube_accs = [all_dataset_results[d]['cube_results']['accuracy'] * 100 for d in ds_names]
        flat_accs = [all_dataset_results[d]['flat_results']['accuracy'] * 100 for d in ds_names]

        bars1 = ax.bar(x - width/2, cube_accs, width, label='Cube (4x4x4)', color=self.COLOR_CUBE, edgecolor='black')
        bars2 = ax.bar(x + width/2, flat_accs, width, label='Flat (64)', color=self.COLOR_FLAT, edgecolor='black')

        ax.set_ylabel('Test Accuracy (%)')
        ax.set_xticks(x)
        ax.set_xticklabels([d.upper() for d in ds_names], rotation=30, ha='right')
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        for bar, acc in zip(bars1, cube_accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{acc:.1f}%', ha='center', fontsize=9, fontweight='bold')
        for bar, acc in zip(bars2, flat_accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{acc:.1f}%', ha='center', fontsize=9, fontweight='bold')

        plt.tight_layout()
        filepath = output_dir / 'cross_dataset_accuracy_comparison.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_cross_dataset_pc_correlations(self, all_dataset_results: Dict[str, Dict],
                                            output_dir: Path):
        """Grouped bar chart of PC-confidence correlations across datasets."""
        ds_names = list(all_dataset_results.keys())
        n_ds = len(ds_names)
        if n_ds == 0:
            return

        num_pcs = self.config.num_pcs_to_analyse
        pc_names = [f'PC{i+1}' for i in range(num_pcs)]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Cross-Dataset PC Correlations (Cube Models)', fontsize=14, fontweight='bold')

        # Pearson r with confidence
        ax = axes[0]
        x = np.arange(num_pcs)
        width = 0.8 / n_ds
        for i, ds in enumerate(ds_names):
            cube_pc = all_dataset_results[ds].get('cube_multi_pc', {}).get('pc_analyses', {})
            corrs = [cube_pc.get(pc, {}).get('corr_pearson', 0) for pc in pc_names]
            ax.bar(x + i * width - (n_ds - 1) * width / 2, corrs, width,
                   label=ds.upper(), color=self.DATASET_COLORS[i % len(self.DATASET_COLORS)], edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.set_ylabel('Pearson r (confidence)')
        ax.set_title('PC vs Confidence Correlation')
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

        # Pearson r with difficulty
        ax = axes[1]
        for i, ds in enumerate(ds_names):
            cube_pc = all_dataset_results[ds].get('cube_multi_pc', {}).get('pc_analyses', {})
            corrs = [cube_pc.get(pc, {}).get('corr_diff_pearson', 0) for pc in pc_names]
            ax.bar(x + i * width - (n_ds - 1) * width / 2, corrs, width,
                   label=ds.upper(), color=self.DATASET_COLORS[i % len(self.DATASET_COLORS)], edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.set_ylabel('Pearson r (difficulty)')
        ax.set_title('PC vs Difficulty Correlation')
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        filepath = output_dir / 'cross_dataset_pc_correlations.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_cross_dataset_fisher_ratios(self, all_dataset_results: Dict[str, Dict],
                                          output_dir: Path):
        """Fisher ratio comparison across datasets."""
        ds_names = list(all_dataset_results.keys())
        n_ds = len(ds_names)
        if n_ds == 0:
            return

        num_pcs = self.config.num_pcs_to_analyse
        pc_names = [f'PC{i+1}' for i in range(num_pcs)]

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cross-Dataset Fisher Ratios (Cube Models)', fontsize=14, fontweight='bold')

        x = np.arange(num_pcs)
        width = 0.8 / n_ds
        for i, ds in enumerate(ds_names):
            cube_pc = all_dataset_results[ds].get('cube_multi_pc', {}).get('pc_analyses', {})
            fishers = [cube_pc.get(pc, {}).get('fisher_ratio', 0) for pc in pc_names]
            bars = ax.bar(x + i * width - (n_ds - 1) * width / 2, fishers, width,
                         label=ds.upper(), color=self.DATASET_COLORS[i % len(self.DATASET_COLORS)], edgecolor='black')

        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.set_ylabel('Fisher Ratio')
        ax.set_title('Fisher Ratio per PC (Class Separability)')
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        filepath = output_dir / 'cross_dataset_fisher_ratios.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_cross_dataset_difficulty_spectra(self, all_dataset_results: Dict[str, Dict],
                                               output_dir: Path):
        """Overlay difficulty distributions from all datasets."""
        ds_names = list(all_dataset_results.keys())
        if not ds_names:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cross-Dataset Difficulty Spectra (Cube Models)', fontsize=14, fontweight='bold')

        for i, ds in enumerate(ds_names):
            diff = all_dataset_results[ds]['cube_results']['difficulty']
            ax.hist(diff, bins=50, alpha=0.5, density=True,
                    color=self.DATASET_COLORS[i % len(self.DATASET_COLORS)],
                    label=f'{ds.upper()} (mean={diff.mean():.3f})')

        ax.set_xlabel('Difficulty (1 - confidence)')
        ax.set_ylabel('Density')
        ax.set_title('Difficulty Distribution Comparison')
        ax.legend(); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = output_dir / 'cross_dataset_difficulty_spectra.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    def plot_grand_summary(self, all_dataset_results: Dict[str, Dict],
                            output_dir: Path):
        """Grand summary combining key findings from all datasets."""
        ds_names = list(all_dataset_results.keys())
        n_ds = len(ds_names)
        if n_ds == 0:
            return

        fig = plt.figure(figsize=(20, 12))
        fig.suptitle('Cube Bottleneck v4 - Grand Summary (All Datasets)',
                     fontsize=16, fontweight='bold')
        gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

        num_pcs = self.config.num_pcs_to_analyse
        pc_names = [f'PC{i+1}' for i in range(num_pcs)]
        # 1. Accuracy comparison
        ax = fig.add_subplot(gs[0, 0])
        x = np.arange(n_ds)
        w = 0.35
        cube_accs = [all_dataset_results[d]['cube_results']['accuracy'] * 100 for d in ds_names]
        flat_accs = [all_dataset_results[d]['flat_results']['accuracy'] * 100 for d in ds_names]
        ax.bar(x - w/2, cube_accs, w, label='Cube', color=self.COLOR_CUBE, edgecolor='black')
        ax.bar(x + w/2, flat_accs, w, label='Flat', color=self.COLOR_FLAT, edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels([d.upper() for d in ds_names], rotation=30, ha='right')
        ax.set_ylabel('Accuracy (%)'); ax.set_title('Test Accuracy')
        ax.set_ylim(0, 105); ax.legend(); ax.grid(True, alpha=0.3, axis='y')

        # 2. Strongest PC correlation per dataset
        ax = fig.add_subplot(gs[0, 1])
        strongest_corrs = []
        strongest_names = []
        for d in ds_names:
            mpc = all_dataset_results[d].get('cube_multi_pc', {})
            sc = mpc.get('strongest_corr', 0) or 0
            sp = mpc.get('strongest_pc', 'N/A') or 'N/A'
            strongest_corrs.append(sc)
            strongest_names.append(sp)
        bar_c = [self.COLOR_INCORRECT if c < 0 else self.COLOR_CORRECT for c in strongest_corrs]
        bars = ax.bar(range(n_ds), strongest_corrs, color=bar_c, edgecolor='black')
        ax.set_xticks(range(n_ds))
        ax.set_xticklabels([d.upper() for d in ds_names], rotation=30, ha='right')
        for bar, c, n in zip(bars, strongest_corrs, strongest_names):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{n}\nr={c:+.3f}', ha='center',
                    va='bottom' if c >= 0 else 'top', fontsize=9)
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.set_ylabel('Pearson r'); ax.set_title('Strongest Difficulty PC')
        ax.grid(True, alpha=0.3, axis='y')

        # 3. Fisher ratio heatmap
        ax = fig.add_subplot(gs[0, 2])
        fisher_matrix = np.zeros((n_ds, num_pcs))
        for i, d in enumerate(ds_names):
            cube_pc = all_dataset_results[d].get('cube_multi_pc', {}).get('pc_analyses', {})
            for j, pc in enumerate(pc_names):
                fisher_matrix[i, j] = cube_pc.get(pc, {}).get('fisher_ratio', 0)
        sns.heatmap(fisher_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                    xticklabels=pc_names, yticklabels=[d.upper() for d in ds_names], ax=ax)
        ax.set_title('Fisher Ratio Heatmap')

        # 4. Difficulty spectra overlay
        ax = fig.add_subplot(gs[1, 0])
        for i, ds in enumerate(ds_names):
            diff = all_dataset_results[ds]['cube_results']['difficulty']
            ax.hist(diff, bins=50, alpha=0.5, density=True,
                    color=self.DATASET_COLORS[i % len(self.DATASET_COLORS)],
                    label=f'{ds.upper()} (u={diff.mean():.3f})')
        ax.set_xlabel('Difficulty'); ax.set_ylabel('Density')
        ax.set_title('Difficulty Spectra'); ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 5. PC correlation heatmap (all datasets)
        ax = fig.add_subplot(gs[1, 1])
        corr_matrix = np.zeros((n_ds, num_pcs))
        for i, d in enumerate(ds_names):
            cube_pc = all_dataset_results[d].get('cube_multi_pc', {}).get('pc_analyses', {})
            for j, pc in enumerate(pc_names):
                corr_matrix[i, j] = cube_pc.get(pc, {}).get('corr_diff_pearson', 0)
        sns.heatmap(corr_matrix, annot=True, fmt='+.3f', cmap='RdBu_r',
                    xticklabels=pc_names, yticklabels=[d.upper() for d in ds_names],
                    ax=ax, center=0, vmin=-1, vmax=1)
        ax.set_title('PC-Difficulty Correlation Heatmap')

        # 6. Key findings text
        ax = fig.add_subplot(gs[1, 2])
        ax.axis('off')
        lines = ["CROSS-DATASET FINDINGS", "=" * 30, ""]
        for d in ds_names:
            r = all_dataset_results[d]
            acc = r['cube_results']['accuracy'] * 100
            mpc = r.get('cube_multi_pc', {})
            sp = mpc.get('strongest_pc', 'N/A')
            sc = mpc.get('strongest_corr', 0) or 0
            mean_diff = r['cube_results']['difficulty'].mean()
            lines.append(f"{d.upper()}:")
            lines.append(f"  Acc={acc:.1f}%  Best={sp} r={sc:+.3f}")
            lines.append(f"  Mean difficulty={mean_diff:.3f}")
            lines.append("")
        text = '\n'.join(lines)
        ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.tight_layout()
        filepath = output_dir / 'grand_summary.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN EXPERIMENT                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _serialise_pc(obj):
    """Recursively strip numpy arrays from PC analysis for JSON serialisation."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ('pca_result', 'pc_values'):
                continue
            cleaned = _serialise_pc(v)
            if cleaned is not None:
                out[k] = cleaned
        return out
    elif isinstance(obj, (list, tuple)):
        return [_serialise_pc(item) for item in obj if not isinstance(item, np.ndarray)]
    elif isinstance(obj, np.ndarray):
        return None
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    else:
        return obj


def run_single_dataset(
    dataset_name: str,
    config: ExperimentConfig,
    logger: ExperimentLogger,
    device: torch.device,
    viz: 'MultiPCVisualiser'
) -> Dict[str, Any]:
    """Run the full pipeline (load -> train -> evaluate -> visualise) for one dataset."""

    ds_dir = logger.dataset_dirs[dataset_name]
    logger.banner(f"DATASET: {dataset_name.upper()}")

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 1: LOAD DATA
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - DATA LOADING"):
        if dataset_name == "mnist":
            loader = MNISTLoader(config, logger)
            X_raw, y_raw, class_names = loader.load()
            n_classes = 10
        elif dataset_name == "cifar10":
            loader = CIFAR10Loader(config, logger)
            X_raw, y_raw, class_names = loader.load()
            n_classes = 10
        elif dataset_name == "cifar100":
            loader = CIFAR100Loader(config, logger)
            X_raw, y_raw, class_names = loader.load()
            n_classes = 100
        elif dataset_name == "cicids":
            cicids_loader = CICIDS2017Loader(config, logger)
            if not cicids_loader.check_dataset_exists():
                logger.info("Dataset not found. Attempting automatic download...")
                cicids_loader.download_dataset()
            df_raw = cicids_loader.load_raw_data()
            X_raw, y_raw = cicids_loader.clean_data(df_raw)
            class_names = cicids_loader.label_encoder.classes_.tolist()
            n_classes = len(class_names)
            # Reshape flat features using per-dataset grid dimensions
            h, w = config.dataset_grids.get('cicids', (config.grid_height, config.grid_width))
            X_raw = X_raw.reshape(-1, 1, h, w)
        elif dataset_name == "unsw_nb15":
            unsw_loader = UNSWNB15Loader(config, logger)
            if not unsw_loader.check_dataset_exists():
                logger.info("Dataset not found. Attempting automatic download...")
                unsw_loader.download_dataset()
            df_raw = unsw_loader.load_raw_data()
            X_raw, y_raw = unsw_loader.clean_data(df_raw)
            class_names = unsw_loader.label_encoder.classes_.tolist()
            n_classes = len(class_names)
            # Reshape flat features using per-dataset grid dimensions
            h, w = config.dataset_grids.get('unsw_nb15', (6, 7))
            X_raw = X_raw.reshape(-1, 1, h, w)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        logger.metric("Samples", len(y_raw))
        logger.metric("Shape", str(X_raw.shape))
        logger.metric("Classes", n_classes)

        # Class distribution
        unique, counts = np.unique(y_raw, return_counts=True)
        rows = []
        for idx, count in zip(unique, counts):
            cname = class_names[idx] if idx < len(class_names) else str(idx)
            pct = 100 * count / len(y_raw)
            rows.append([cname[:30], f"{count:,}", f"{pct:.2f}%"])
        logger.table(["Class", "Count", "Pct"], rows, title="Class Distribution")

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 2: PREPARE DATA
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - DATA PREPARATION (NO LEAKAGE)"):
        preparer = DataPreparer(config, logger)
        splits = preparer.create_splits(
            X_raw, y_raw, n_classes, class_names, dataset_type=dataset_name
        )

        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(splits['X_train']),
                          torch.LongTensor(splits['y_train'])),
            batch_size=config.batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(splits['X_val']),
                          torch.LongTensor(splits['y_val'])),
            batch_size=config.batch_size, shuffle=False, num_workers=0
        )
        test_loader = DataLoader(
            TensorDataset(torch.FloatTensor(splits['X_test']),
                          torch.LongTensor(splits['y_test'])),
            batch_size=config.batch_size, shuffle=False, num_workers=0
        )

        in_channels = splits['in_channels']
        input_features = splits['input_features']
        num_classes = splits['n_classes']

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 3: TRAIN CUBE MODEL
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - TRAINING CUBE BOTTLENECK"):
        cube_model = CubeBottleneckNet(
            num_classes=num_classes, cube_size=config.cube_size,
            in_channels=in_channels, dropout=config.dropout_rate
        )
        cube_trainer = Trainer(config, logger, device, output_dir=ds_dir)
        cube_model = cube_trainer.train(cube_model, train_loader, val_loader,
                                         f"{dataset_name}_Cube_4x4x4")

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 4: TRAIN FLAT BASELINE
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - TRAINING FLAT BASELINE"):
        flat_model = FlatBaselineNet(
            num_classes=num_classes, input_features=input_features,
            bottleneck_size=config.cube_size ** 3, dropout=config.dropout_rate
        )
        flat_trainer = Trainer(config, logger, device, output_dir=ds_dir)
        flat_model = flat_trainer.train(flat_model, train_loader, val_loader,
                                         f"{dataset_name}_Flat_64")

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 5: EVALUATION
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - EVALUATION"):
        evaluator = Evaluator(config, logger, device)

        logger.info("Evaluating Cube model...")
        cube_results = evaluator.evaluate(cube_model, test_loader, class_names)

        logger.info("Evaluating Flat model...")
        flat_results = evaluator.evaluate(flat_model, test_loader, class_names)

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 6: MULTI-PC ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - MULTI-PC ANALYSIS"):
        logger.info("Analysing Cube model (PC1-PC5)...")
        cube_multi_pc = evaluator.analyse_multi_pc(cube_results)

        logger.info("Analysing Flat model (PC1-PC5)...")
        flat_multi_pc = evaluator.analyse_multi_pc(flat_results)

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 7: PER-DATASET VISUALISATIONS
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage(f"{dataset_name} - VISUALISATIONS"):
        # Training curves
        viz.plot_training_history(cube_trainer.history, ds_dir,
                                  f"{dataset_name} Cube (4x4x4)")
        viz.plot_training_history(flat_trainer.history, ds_dir,
                                  f"{dataset_name} Flat (64)")

        # Individual PC analysis
        logger.info("Generating per-PC analysis plots (Cube)...")
        viz.plot_individual_pc_analysis(cube_results, cube_multi_pc, ds_dir,
                                         f"{dataset_name} Cube Bottleneck")
        logger.info("Generating per-PC analysis plots (Flat)...")
        viz.plot_individual_pc_analysis(flat_results, flat_multi_pc, ds_dir,
                                         f"{dataset_name} Flat Baseline")

        # Multi-PC dashboards
        viz.plot_multi_pc_dashboard(cube_results, cube_multi_pc, ds_dir,
                                     f"{dataset_name} Cube Bottleneck")
        viz.plot_multi_pc_dashboard(flat_results, flat_multi_pc, ds_dir,
                                     f"{dataset_name} Flat Baseline")

        # PC-pair interaction plots
        viz.plot_pc_pairs(cube_results, cube_multi_pc, ds_dir,
                           f"{dataset_name} Cube Bottleneck")
        viz.plot_pc_pairs(flat_results, flat_multi_pc, ds_dir,
                           f"{dataset_name} Flat Baseline")

        # v4+ Violin plots (correct vs incorrect)
        logger.info("Generating PC violin plots...")
        viz.plot_pc_violins(cube_results, cube_multi_pc, ds_dir,
                             f"{dataset_name} Cube Bottleneck")

        # v4+ Difficulty landscape (PC1 vs PC2 with KDE contours + hexbin)
        logger.info("Generating difficulty landscape...")
        viz.plot_difficulty_landscape(cube_results, cube_multi_pc, ds_dir,
                                      f"{dataset_name} Cube Bottleneck")

        # v4+ t-SNE of bottleneck activations
        logger.info("Generating t-SNE visualisation...")
        try:
            viz.plot_bottleneck_tsne(cube_results, ds_dir,
                                      f"{dataset_name} Cube Bottleneck")
        except Exception as e:
            logger.warning(f"t-SNE visualisation failed (non-fatal): {e}")

        # Model comparison
        viz.plot_model_comparison(cube_results, flat_results,
                                   cube_multi_pc, flat_multi_pc, ds_dir)

        # Results summary
        viz.plot_results_summary(cube_results, flat_results,
                                  cube_multi_pc, flat_multi_pc, ds_dir)

        # v4+ Standalone individual figures (for dissertation)
        logger.info("Generating standalone individual figures...")
        viz.plot_key_individual_figures(cube_results, cube_multi_pc, ds_dir,
                                        f"{dataset_name} Cube Bottleneck")
        viz.plot_key_individual_figures(flat_results, flat_multi_pc, ds_dir,
                                        f"{dataset_name} Flat Baseline")
        viz.plot_model_comparison_individual(cube_results, flat_results,
                                              cube_multi_pc, flat_multi_pc, ds_dir)

    # Save models
    torch.save(cube_model.state_dict(), ds_dir / 'cube_model.pt')
    torch.save(flat_model.state_dict(), ds_dir / 'flat_model.pt')
    logger.success(f"Models saved to {ds_dir}")

    # Save raw numerical data as .npz (predictions, difficulties, bottleneck PCA)
    for tag, res, mpc in [('cube', cube_results, cube_multi_pc),
                           ('flat', flat_results, flat_multi_pc)]:
        npz_data = {
            'predictions': res['predictions'],
            'labels': res['labels'],
            'confidences': res['confidences'],
            'difficulty': res['difficulty'],
            'correct_mask': res['correct_mask'],
        }
        if res.get('bottlenecks') is not None:
            npz_data['bottlenecks'] = res['bottlenecks']
        pca_result = mpc.get('pca_result')
        if pca_result is not None:
            npz_data['pca_result'] = pca_result
        for pc_name, pc_data in mpc.get('pc_analyses', {}).items():
            npz_data[f'{pc_name}_values'] = pc_data['pc_values']
        np.savez_compressed(ds_dir / f'{tag}_raw_data.npz', **npz_data)
    logger.success(f"Raw numerical data saved to {ds_dir}")

    # Store metrics for this dataset
    ds_metrics = {
        'data': {
            'total_samples': len(y_raw),
            'n_classes': num_classes,
            'class_names': class_names,
            'in_channels': in_channels,
            'input_features': input_features,
        },
        'training': {
            'cube': cube_trainer.history,
            'flat': flat_trainer.history,
        },
        'evaluation': {
            'cube': {
                'accuracy': cube_results['accuracy'],
                'precision': cube_results['precision'],
                'recall': cube_results['recall'],
                'f1': cube_results['f1'],
                'mean_difficulty': float(cube_results['difficulty'].mean()),
                'per_class_report': cube_results['per_class'],
            },
            'flat': {
                'accuracy': flat_results['accuracy'],
                'precision': flat_results['precision'],
                'recall': flat_results['recall'],
                'f1': flat_results['f1'],
                'mean_difficulty': float(flat_results['difficulty'].mean()),
                'per_class_report': flat_results['per_class'],
            },
        },
        'multi_pc_analysis': {
            'cube': _serialise_pc(cube_multi_pc),
            'flat': _serialise_pc(flat_multi_pc),
        },
    }

    return {
        'cube_results': cube_results,
        'flat_results': flat_results,
        'cube_multi_pc': cube_multi_pc,
        'flat_multi_pc': flat_multi_pc,
        'cube_trainer': cube_trainer,
        'flat_trainer': flat_trainer,
        'ds_metrics': ds_metrics,
    }


def main():
    """Run the complete v4 multi-dataset experiment."""

    # ═══════════════════════════════════════════════════════════════════════
    # INITIALIZATION
    # ═══════════════════════════════════════════════════════════════════════
    config = ExperimentConfig()
    logger = ExperimentLogger(config)

    logger.banner("CUBE BOTTLENECK v4 - MULTI-DATASET (MNIST / CIFAR-10 / CIFAR-100 / CICIDS / UNSW-NB15)")

    logger.info(f"Output directory: {logger.run_dir}")
    logger.info(f"Random seed: {config.random_seed}")
    logger.info(f"Datasets: {', '.join(config.datasets_to_run)}")
    logger.info(f"PCs to analyse: PC1 through PC{config.num_pcs_to_analyse}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)

    viz = MultiPCVisualiser(config, logger)

    # ═══════════════════════════════════════════════════════════════════════
    # RUN EACH DATASET
    # ═══════════════════════════════════════════════════════════════════════
    all_dataset_results: Dict[str, Dict] = {}

    for ds_name in config.datasets_to_run:
        try:
            result = run_single_dataset(ds_name, config, logger, device, viz)
            all_dataset_results[ds_name] = result
            logger.metrics['datasets'][ds_name] = result['ds_metrics']
            logger.save_metrics("metrics_intermediate.json")
        except Exception as e:
            logger.error(f"Dataset '{ds_name}' failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 8: CROSS-DATASET COMPARISON
    # ═══════════════════════════════════════════════════════════════════════
    if len(all_dataset_results) >= 2:
        with logger.stage("CROSS-DATASET COMPARISON"):
            cross_dir = logger.dataset_dirs['cross_dataset']

            logger.info("Generating cross-dataset accuracy comparison...")
            viz.plot_cross_dataset_accuracy(all_dataset_results, cross_dir)

            logger.info("Generating cross-dataset PC correlations...")
            viz.plot_cross_dataset_pc_correlations(all_dataset_results, cross_dir)

            logger.info("Generating cross-dataset Fisher ratios...")
            viz.plot_cross_dataset_fisher_ratios(all_dataset_results, cross_dir)

            logger.info("Generating cross-dataset difficulty spectra...")
            viz.plot_cross_dataset_difficulty_spectra(all_dataset_results, cross_dir)

            logger.info("Generating cross-dataset radar chart...")
            viz.plot_cross_dataset_radar(all_dataset_results, cross_dir)

            logger.info("Generating cross-dataset difficulty violins...")
            viz.plot_cross_dataset_violins(all_dataset_results, cross_dir)

            logger.info("Generating grand summary...")
            viz.plot_grand_summary(all_dataset_results, cross_dir)

    # ═══════════════════════════════════════════════════════════════════════
    # STAGE 9: FINAL SUMMARY
    # ═══════════════════════════════════════════════════════════════════════
    with logger.stage("FINAL SUMMARY"):
        logger.info("")
        logger.info("=" * 70)
        logger.info("  EXPERIMENT RESULTS (v4 Multi-Dataset)")
        logger.info("=" * 70)

        for ds_name, result in all_dataset_results.items():
            cube_r = result['cube_results']
            flat_r = result['flat_results']
            cube_mpc = result['cube_multi_pc']

            acc_cube = cube_r['accuracy'] * 100
            acc_flat = flat_r['accuracy'] * 100

            logger.info("")
            logger.info(f"  --- {ds_name.upper()} ---")
            logger.info(f"  Cube Accuracy:      {acc_cube:6.2f}%")
            logger.info(f"  Flat Accuracy:      {acc_flat:6.2f}%")
            logger.info(f"  Difference:         {acc_cube - acc_flat:+6.2f}%")
            logger.info(f"  Mean Difficulty:    {cube_r['difficulty'].mean():.4f}")

            cube_pcs = cube_mpc.get('pc_analyses', {})
            for pc_name, analysis in cube_pcs.items():
                r = analysis['corr_pearson']
                p = analysis['p_pearson']
                fr = analysis['fisher_ratio']
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
                logger.info(f"    {pc_name}: r={r:+.4f} {sig}  Fisher={fr:.3f}  "
                            f"{analysis['interpretation']}")

            strongest = cube_mpc.get('strongest_pc')
            if strongest:
                logger.success(f"  Best difficulty PC: {strongest} "
                              f"(r={cube_mpc['strongest_corr']:+.4f})")

        # Save final metrics
        logger.save_metrics()

        # List all generated files (recursive)
        logger.info("")
        logger.info("Generated files:")
        for subdir in sorted(logger.run_dir.iterdir()):
            if subdir.is_dir():
                all_files = sorted(subdir.rglob("*"))
                file_count = sum(1 for f in all_files if f.is_file())
                logger.info(f"  {subdir.name}/ ({file_count} files)")
                for f in sorted(subdir.rglob("*")):
                    if f.is_file():
                        size_kb = f.stat().st_size / 1024
                        rel = f.relative_to(subdir)
                        logger.detail(f"  {rel} ({size_kb:.0f} KB)")
            elif subdir.is_file():
                size_kb = subdir.stat().st_size / 1024
                logger.detail(f"{subdir.name} ({size_kb:.0f} KB)")

        logger.info("")
        logger.info(f"Total runtime: {logger.elapsed()}")
        logger.info(f"All results saved to: {logger.run_dir}")

    return {
        'all_dataset_results': all_dataset_results,
        'output_dir': logger.run_dir
    }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           ENTRY POINT                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    print("""
======================================================================
  CUBE BOTTLENECK EXPERIMENT v4 - MULTI-DATASET
  MNIST + CIFAR-10 + CIFAR-100 + CICIDS2017 + UNSW-NB15

  PhD Research: Compression as Analytical Instrument
  Birkbeck University of London

  v4 Features:
    - Multi-dataset: MNIST, CIFAR-10, CIFAR-100, CICIDS2017, UNSW-NB15
    - Continuous difficulty (1 - confidence)
    - Fisher ratio per PC
    - Cross-dataset comparison visualisations
    - Multi-PC analysis (PC1 through PC5)
    - Per-dataset grid dimensions for tabular data
======================================================================
    """)

    try:
        results = main()

        if results:
            print("\n" + "=" * 70)
            print("  EXPERIMENT COMPLETED SUCCESSFULLY")
            print(f"  Results saved to: {results['output_dir']}")
            print("=" * 70)

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    except KeyboardInterrupt:
        print("\n\n[WARN] Experiment interrupted by user")
        sys.exit(1)

    except Exception as e:
        print(f"\n[ERROR] Experiment failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
