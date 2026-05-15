#!/usr/bin/env python3
"""
â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
â•‘                                                                              â•‘
â•‘   CUBE BOTTLENECK INTRUSION DETECTION SYSTEM - CICIDS2017 EXPERIMENT v3      â•‘
â•‘                                                                              â•‘
â•‘   Research Question:                                                         â•‘
â•‘     Do principal components (PC1-PC5) of the compression bottleneck encode   â•‘
â•‘     "attack difficulty" rather than attack category, mirroring findings      â•‘
â•‘     from image datasets?                                                     â•‘
â•‘                                                                              â•‘
â•‘   v3 Enhancements over v2:                                                   â•‘
â•‘     â€¢ Multi-PC analysis: PC1, PC2, PC3, PC4, PC5 individually               â•‘
â•‘     â€¢ Live training visualizations (loss/accuracy curves updated per epoch)  â•‘
â•‘     â€¢ Per-PC difficulty correlation heatmaps                                 â•‘
â•‘     â€¢ Combined PC interaction analysis (PC pairs)                            â•‘
â•‘     â€¢ Enhanced statistical tests (KS test, Mann-Whitney, effect sizes)       â•‘
â•‘     â€¢ Difficulty spectrum visualisations per component                       â•‘
â•‘     â€¢ Comprehensive results dashboard saved during & after experiment        â•‘
â•‘                                                                              â•‘
â•‘   Author: Ivelin Angelov                                                     â•‘
â•‘   Institution: Birkbeck University of London                                 â•‘
â•‘   Project: PhD Dissertation - Neural Network Compression as Analytical Tool  â•‘
â•‘                                                                              â•‘
â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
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

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, f1_score
)

warnings.filterwarnings('ignore')


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           CONFIGURATION                                    â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

@dataclass
class ExperimentConfig:
    """Central configuration for the experiment."""

    # PATHS
    data_dir: str = "./cicids2017_data"
    output_dir: str = "./cicids_results_v3"

    # EXPERIMENT
    experiment_name: str = "CICIDS2017_CubeBottleneck_v3_MultiPC"
    random_seed: int = 42

    # DATA SPLITS
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # ARCHITECTURE
    cube_size: int = 4
    grid_height: int = 6
    grid_width: int = 13  # 6 * 13 = 78

    # TRAINING
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    epochs: int = 25
    early_stopping_patience: int = 6
    dropout_rate: float = 0.3

    # MULTI-PC ANALYSIS (v3 key change)
    num_pcs_to_analyse: int = 5  # Analyse PC1 through PC5
    pca_components: int = 10
    tsne_perplexity: int = 30
    min_samples_per_class: int = 50

    # LIVE VISUALISATION
    live_plot_interval: int = 1  # Save training plot every N epochs

    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        assert abs(total - 1.0) < 1e-6, f"Split ratios must sum to 1.0, got {total}"
        expected_features = self.grid_height * self.grid_width
        assert expected_features == 78, f"Grid {self.grid_height}x{self.grid_width}={expected_features}, expected 78"
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           LOGGING SYSTEM                                   â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class ExperimentLogger:
    """Professional logging with console and file output."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.start_time = datetime.now()

        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(config.output_dir) / f"run_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger('CICIDS_v3')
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
            'data': {},
            'training': {},
            'evaluation': {},
            'multi_pc_analysis': {}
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


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           DATA LOADING                                     â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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
        self.logger.info("Cleaning data...")
        label_col = None
        for col in [' Label', 'Label', 'label']:
            if col in df.columns:
                label_col = col
                break
        if label_col is None:
            raise ValueError(f"Label column not found. Columns: {df.columns.tolist()[:10]}...")
        self.logger.detail(f"Label column: '{label_col}'")
        y_raw = df[label_col].values
        feature_df = df.drop(columns=[label_col], errors='ignore')
        for col in self.COLUMNS_TO_DROP:
            if col in feature_df.columns:
                feature_df = feature_df.drop(columns=[col])
        numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_df = feature_df[numeric_cols]
        self.logger.detail(f"Numeric features: {len(numeric_cols)}")
        self.feature_names = numeric_cols
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        valid_mask = ~feature_df.isna().any(axis=1)
        X = feature_df[valid_mask].values.astype(np.float32)
        y_raw = y_raw[valid_mask]
        self.logger.detail(f"Samples after cleaning: {len(X):,}")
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


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           DATA PREPARATION                                 â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class DataPreparer:
    """Handles data splitting with NO DATA LEAKAGE."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        self.scaler: Optional[StandardScaler] = None

    def create_splits(self, X: np.ndarray, y: np.ndarray, label_encoder: LabelEncoder) -> Dict[str, Any]:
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
        self._verify_stratification(y, y_train, y_val, y_test, label_encoder)

        # STEP 2: Fit scaler on training data ONLY
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        # STEP 3: Transform val/test with training-fitted scaler
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)

        # STEP 4: Reshape for CNN input
        h, w = self.config.grid_height, self.config.grid_width

        def reshape_to_grid(X_scaled):
            return X_scaled.reshape(X_scaled.shape[0], 1, h, w).astype(np.float32)

        return {
            'X_train': reshape_to_grid(X_train_scaled),
            'y_train': y_train,
            'X_val': reshape_to_grid(X_val_scaled),
            'y_val': y_val,
            'X_test': reshape_to_grid(X_test_scaled),
            'y_test': y_test,
            'scaler': self.scaler,
            'n_features': X.shape[1],
            'n_classes': len(label_encoder.classes_)
        }

    def _verify_stratification(
        self,
        y_all: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        y_test: np.ndarray,
        label_encoder: LabelEncoder
    ):
        """Verify class distributions are similar across splits."""
        n_classes = len(label_encoder.classes_)

        # Calculate distributions
        dist_all = np.bincount(y_all, minlength=n_classes) / len(y_all)
        dist_train = np.bincount(y_train, minlength=n_classes) / len(y_train)
        dist_val = np.bincount(y_val, minlength=n_classes) / len(y_val)
        dist_test = np.bincount(y_test, minlength=n_classes) / len(y_test)

        # Check max deviation
        max_dev_train = np.abs(dist_all - dist_train).max()
        max_dev_val = np.abs(dist_all - dist_val).max()
        max_dev_test = np.abs(dist_all - dist_test).max()

        max_deviation = max(max_dev_train, max_dev_val, max_dev_test)

        if max_deviation < 0.02:
            self.logger.success(f"Stratification verified: max deviation {max_deviation:.3f}")
        else:
            self.logger.warning(f"Class distribution deviation: {max_deviation:.3f}")


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           MODEL ARCHITECTURES                              â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class CubeBottleneckNet(nn.Module):
    """3D Cube Bottleneck Network for Intrusion Detection."""

    def __init__(self, num_classes: int, cube_size: int = 4, dropout: float = 0.3):
        super().__init__()
        self.cube_size = cube_size
        self.num_classes = num_classes
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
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


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                    LIVE TRAINING VISUALISER (v3 NEW)                       â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           TRAINING                                         â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class Trainer:
    """Training loop with validation, early stopping, and live visualisation."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger, device: torch.device):
        self.config = config
        self.logger = logger
        self.device = device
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
        live_viz = LiveTrainingVisualiser(self.logger.run_dir, model_name)

        best_val_acc = 0.0
        best_state = None
        patience_counter = 0

        self.logger.info("  Epoch | Train Loss | Train Acc |  Val Loss  |  Val Acc  |   LR    | Status")
        self.logger.info("  ------+------------+-----------+------------+-----------+---------+--------")

        for epoch in range(self.config.epochs):
            # --- Training ---
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            for X_batch, y_batch in train_loader:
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
            train_loss /= train_total
            train_acc = 100.0 * train_correct / train_total

            # --- Validation ---
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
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

            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)

            # Live visualisation update
            if (epoch + 1) % self.config.live_plot_interval == 0:
                live_viz.update(epoch + 1, train_loss, val_loss, train_acc, val_acc, current_lr)

            # Early stopping check
            status = ""
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                status = "* Best"
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    status = "STOP"

            self.logger.info(
                f"  {epoch+1:5d} | {train_loss:10.4f} | {train_acc:8.2f}% | "
                f"{val_loss:10.4f} | {val_acc:8.2f}% | {current_lr:.5f} | {status}"
            )

            if patience_counter >= self.config.early_stopping_patience:
                self.logger.warning(f"Early stopping at epoch {epoch+1}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)
            model = model.to(self.device)

        self.logger.success(f"Training complete. Best val accuracy: {best_val_acc:.2f}%")
        return model


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                   EVALUATION & MULTI-PC ANALYSIS (v3 CORE)                 â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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

        self.logger.info("Test Set Results:")
        self.logger.metric("Accuracy", f"{accuracy*100:.2f}%")
        self.logger.metric("Precision (weighted)", f"{precision*100:.2f}%")
        self.logger.metric("Recall (weighted)", f"{recall*100:.2f}%")
        self.logger.metric("F1 Score (weighted)", f"{f1*100:.2f}%")

        return {
            'predictions': preds, 'labels': labels, 'probabilities': probs,
            'confidences': confidences, 'correct_mask': correct_mask,
            'bottlenecks': bottlenecks, 'accuracy': accuracy,
            'precision': precision, 'recall': recall, 'f1': f1,
            'per_class': per_class_report, 'class_names': class_names
        }

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # v3 CORE: Multi-PC Analysis (PC1 through PC5)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def analyse_multi_pc(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyse PC1 through PC5 individually for difficulty encoding.

        For each PC we compute:
          - Pearson & Spearman correlation with prediction confidence
          - Point-biserial correlation with correctness
          - Mann-Whitney U test: correct vs incorrect samples
          - KS test: correct vs incorrect distributions
          - Cohen's d effect size
          - Per-class mean PC value and accuracy correlation
        """
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("  MULTI-PC DIFFICULTY ANALYSIS (PC1 through PC5)")
        self.logger.info("=" * 60)

        bottlenecks = results['bottlenecks']
        labels = results['labels']
        confidences = results['confidences']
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
            self.logger.detail(f"Spearman rho:            {corr_spearman:+.4f}  (p={p_spearman:.2e})")
            self.logger.detail(f"Point-biserial (correct):{corr_correct:+.4f}  (p={p_correct:.2e})")
            self.logger.detail(f"Mann-Whitney U:          stat={mw_stat:.0f}  (p={mw_p:.2e})")
            self.logger.detail(f"KS test:                 D={ks_stat:.4f}  (p={ks_p:.2e})")
            self.logger.detail(f"Cohen's d:               {cohens_d:+.4f}")

            # Interpretation
            if abs(corr_pearson) > 0.1 and p_pearson < 0.05:
                if corr_pearson < 0:
                    interp = "DIFFICULTY (higher PC -> harder)"
                else:
                    interp = "EASINESS (higher PC -> easier)"
            else:
                interp = "NO SIGNIFICANT CORRELATION"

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
                class_acc = correct_mask[mask].mean()
                class_stats.append({
                    'class': cname,
                    'n_samples': int(n_samples),
                    'pc_mean': float(class_pc.mean()),
                    'pc_std': float(class_pc.std()),
                    'confidence': float(class_conf.mean()),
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
                f"{corr_correct:+.4f}",
                f"{cohens_d:+.4f}",
                f"{ks_stat:.4f}",
                interp[:25]
            ])

            pc_analyses[f'PC{pc_num}'] = {
                'pc_values': pc_values,
                'variance_explained': float(pca.explained_variance_ratio_[pc_idx]),
                'corr_pearson': float(corr_pearson),
                'p_pearson': float(p_pearson),
                'corr_spearman': float(corr_spearman),
                'p_spearman': float(p_spearman),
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
            ["PC", "Var%", "r(conf)", "Sig", "r(corr)", "Cohen d", "KS D", "Interpretation"],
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


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                    MULTI-PC VISUALISER (v3 NEW)                            â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class MultiPCVisualiser:
    """Generate comprehensive visualisations for all PCs."""

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        self.config = config
        self.logger = logger
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams['figure.facecolor'] = 'white'
        plt.rcParams['axes.facecolor'] = 'white'

    def plot_training_history(self, history: Dict, output_dir: Path, model_name: str):
        """Final training curves."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f'{model_name} - Training History', fontsize=14, fontweight='bold')
        epochs = range(1, len(history['train_loss']) + 1)

        axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
        axes[0].plot(epochs, history['val_loss'], 'r-', label='Val', linewidth=2)
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].set_title('Loss')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=2)
        axes[1].plot(epochs, history['val_acc'], 'r-', label='Val', linewidth=2)
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)'); axes[1].set_title('Accuracy')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        axes[2].plot(epochs, history['lr'], 'g-', linewidth=2)
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('LR'); axes[2].set_title('Learning Rate')
        axes[2].set_yscale('log'); axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_training_final.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # v3: Individual PC analysis plots
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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

            # 1. PC vs Confidence scatter
            ax = axes[0, 0]
            colors_arr = np.where(correct_mask, 'green', 'red')
            ax.scatter(pc_values, confidences, c=colors_arr, alpha=0.2, s=3)
            z = np.polyfit(pc_values, confidences, 1)
            p_fn = np.poly1d(z)
            x_range = np.linspace(pc_values.min(), pc_values.max(), 100)
            ax.plot(x_range, p_fn(x_range), 'k--', linewidth=2)
            ax.set_xlabel(pc_name); ax.set_ylabel('Confidence')
            ax.set_title(f'{pc_name} vs Confidence (r={analysis["corr_pearson"]:+.4f})')
            ax.legend(['Trend', 'Correct', 'Incorrect'], markerscale=3, loc='upper right')
            ax.grid(True, alpha=0.3)

            # 2. PC distribution: correct vs incorrect
            ax = axes[0, 1]
            ax.hist(pc_values[correct_mask], bins=50, alpha=0.6, label='Correct', density=True, color='green')
            if (~correct_mask).sum() > 0:
                ax.hist(pc_values[~correct_mask], bins=50, alpha=0.6, label='Incorrect', density=True, color='red')
            ax.set_xlabel(pc_name); ax.set_ylabel('Density')
            ax.set_title(f'{pc_name} Distribution: Correct vs Incorrect\n(KS D={analysis["ks_stat"]:.4f})')
            ax.legend(); ax.grid(True, alpha=0.3)

            # 3. Box plot by difficulty tier
            ax = axes[0, 2]
            if class_stats:
                easy = [s['pc_mean'] for s in class_stats if s['accuracy'] > 0.95]
                medium = [s['pc_mean'] for s in class_stats if 0.80 <= s['accuracy'] <= 0.95]
                hard = [s['pc_mean'] for s in class_stats if s['accuracy'] < 0.80]
                data_to_plot = []
                tick_labels = []
                colors_box = []
                if easy:
                    data_to_plot.append(easy); tick_labels.append(f'Easy\n(n={len(easy)})'); colors_box.append('#2ecc71')
                if medium:
                    data_to_plot.append(medium); tick_labels.append(f'Medium\n(n={len(medium)})'); colors_box.append('#f39c12')
                if hard:
                    data_to_plot.append(hard); tick_labels.append(f'Hard\n(n={len(hard)})'); colors_box.append('#e74c3c')
                if data_to_plot:
                    bp = ax.boxplot(data_to_plot, tick_labels=tick_labels, patch_artist=True)
                    for patch, color in zip(bp['boxes'], colors_box):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.7)
            ax.set_ylabel(f'Mean {pc_name}')
            ax.set_title(f'{pc_name} by Difficulty Tier')
            ax.grid(True, alpha=0.3)

            # 4. Class ranking by this PC
            ax = axes[1, 0]
            if class_stats:
                names = [s['class'][:20] for s in class_stats]
                pc_means = [s['pc_mean'] for s in class_stats]
                bar_colors = ['#2ecc71' if s['accuracy'] > 0.95
                              else '#e74c3c' if s['accuracy'] < 0.80
                              else '#f39c12' for s in class_stats]
                ax.barh(names, pc_means, color=bar_colors)
                ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel(f'Mean {pc_name}')
            ax.set_title(f'Classes Ranked by {pc_name}')
            ax.grid(True, alpha=0.3, axis='x')

            # 5. Class accuracy vs PC mean
            ax = axes[1, 1]
            if class_stats:
                pc_m = [s['pc_mean'] for s in class_stats]
                accs = [s['accuracy'] * 100 for s in class_stats]
                ax.scatter(pc_m, accs, s=80, c=accs, cmap='RdYlGn', edgecolors='black', linewidth=1)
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
            ax.set_title(f'{pc_name} Distribution by Attack Type')
            ax.legend(loc='upper right', fontsize=7)
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            filepath = output_dir / f'{safe}_{pc_name.lower()}_analysis.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            self.logger.success(f"Saved: {filepath}")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # v3: Multi-PC summary dashboard
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def plot_multi_pc_dashboard(self, results: Dict, multi_pc: Dict,
                                 output_dir: Path, model_name: str):
        """Single dashboard comparing all PCs."""
        pc_analyses = multi_pc.get('pc_analyses', {})
        num_pcs = len(pc_analyses)
        if num_pcs == 0:
            return

        fig = plt.figure(figsize=(20, 16))
        fig.suptitle(f'{model_name} - Multi-PC Difficulty Dashboard (PC1-PC{num_pcs})',
                     fontsize=16, fontweight='bold')

        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

        # 1. Correlation bar chart: each PC vs confidence
        ax = fig.add_subplot(gs[0, 0])
        pc_names = list(pc_analyses.keys())
        corrs = [pc_analyses[k]['corr_pearson'] for k in pc_names]
        p_vals = [pc_analyses[k]['p_pearson'] for k in pc_names]
        bar_colors = ['#e74c3c' if c < -0.1 and p < 0.05
                      else '#2ecc71' if c > 0.1 and p < 0.05
                      else '#bdc3c7' for c, p in zip(corrs, p_vals)]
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
        bar_colors_d = ['#3498db' if abs(d) > 0.2 else '#bdc3c7' for d in cohens]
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
        ax.bar(pc_names, individual, color='#3498db', alpha=0.7, label='Individual')
        ax.plot(pc_names, cumulative, 'ro-', linewidth=2, label='Cumulative')
        ax.set_ylabel('Variance Explained (%)')
        ax.set_title('PCA Variance Explained')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # 4. KS statistic bar chart
        ax = fig.add_subplot(gs[1, 0])
        ks_stats = [pc_analyses[k]['ks_stat'] for k in pc_names]
        ks_ps = [pc_analyses[k]['ks_p'] for k in pc_names]
        bar_colors_ks = ['#9b59b6' if p < 0.05 else '#bdc3c7' for p in ks_ps]
        bars = ax.bar(pc_names, ks_stats, color=bar_colors_ks, edgecolor='black')
        ax.set_ylabel('KS Statistic D')
        ax.set_title('KS Test: Correct vs Incorrect Distributions')
        for bar, d, p in zip(bars, ks_stats, ks_ps):
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{d:.4f} {sig}', ha='center', va='bottom', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 5. PC pair scatter: PC1 vs PC2 coloured by confidence
        ax = fig.add_subplot(gs[1, 1])
        pca_result = multi_pc['pca_result']
        if pca_result.shape[1] >= 2:
            sc = ax.scatter(pca_result[:, 0], pca_result[:, 1],
                           c=results['confidences'], cmap='RdYlGn', alpha=0.3, s=3)
            plt.colorbar(sc, ax=ax, label='Confidence')
            ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
            ax.set_title('PC1 vs PC2 (coloured by confidence)')
            ax.grid(True, alpha=0.3)

        # 6. PC pair scatter: PC1 vs PC2 coloured by correctness
        ax = fig.add_subplot(gs[1, 2])
        if pca_result.shape[1] >= 2:
            colors_corr = np.where(results['correct_mask'], '#2ecc71', '#e74c3c')
            ax.scatter(pca_result[:, 0], pca_result[:, 1], c=colors_corr, alpha=0.2, s=3)
            ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
            ax.set_title('PC1 vs PC2 (correct=green, incorrect=red)')
            ax.grid(True, alpha=0.3)

        # 7. Confusion matrix
        ax = fig.add_subplot(gs[2, 0])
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

        # 8. Per-class accuracy bars
        ax = fig.add_subplot(gs[2, 1])
        # Use PC1 class stats for ordering
        if 'PC1' in pc_analyses:
            cs = pc_analyses['PC1']['class_stats']
            sorted_cs = sorted(cs, key=lambda x: x['accuracy'])
            names = [s['class'][:20] for s in sorted_cs]
            accs = [s['accuracy'] * 100 for s in sorted_cs]
            bar_colors_acc = ['#2ecc71' if a > 95 else '#e74c3c' if a < 80 else '#f39c12' for a in accs]
            ax.barh(names, accs, color=bar_colors_acc)
            ax.axvline(x=90, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Accuracy (%)'); ax.set_title('Per-Class Accuracy')
            ax.set_xlim(0, 105); ax.grid(True, alpha=0.3, axis='x')

        # 9. Correlation heatmap: PC vs PC
        ax = fig.add_subplot(gs[2, 2])
        if pca_result.shape[1] >= num_pcs:
            pc_corr_matrix = np.corrcoef(pca_result[:, :num_pcs].T)
            sns.heatmap(pc_corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                        xticklabels=pc_names, yticklabels=pc_names, ax=ax,
                        center=0, vmin=-1, vmax=1)
            ax.set_title('PC Inter-correlation')

        plt.tight_layout()
        safe = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        filepath = output_dir / f'{safe}_multi_pc_dashboard.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.success(f"Saved: {filepath}")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # v3: Model comparison
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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
        bars = ax.bar(models, accuracies, color=['#3498db', '#e74c3c'], edgecolor='black')
        ax.set_ylabel('Test Accuracy (%)'); ax.set_title('Test Accuracy')
        ax.set_ylim(0, 105)
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.2f}%', ha='center', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # 2. F1 comparison
        ax = axes[0, 1]
        f1s = [cube_results['f1'] * 100, flat_results['f1'] * 100]
        bars = ax.bar(models, f1s, color=['#3498db', '#e74c3c'], edgecolor='black')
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
        ax.bar(x - width/2, cube_corrs, width, label='Cube', color='#3498db', edgecolor='black')
        ax.bar(x + width/2, flat_corrs, width, label='Flat', color='#e74c3c', edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.set_ylabel('Pearson r'); ax.set_title('PC-Confidence Correlation')
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.legend(); ax.grid(True, alpha=0.3, axis='y')

        # 4. Cohen's d comparison
        ax = axes[1, 0]
        cube_ds = [cube_pcs[k]['cohens_d'] for k in pc_names]
        flat_ds = [flat_pcs.get(k, {}).get('cohens_d', 0) for k in pc_names]
        ax.bar(x - width/2, cube_ds, width, label='Cube', color='#3498db', edgecolor='black')
        ax.bar(x + width/2, flat_ds, width, label='Flat', color='#e74c3c', edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(pc_names)
        ax.set_ylabel("Cohen's d"); ax.set_title('Effect Size Comparison')
        ax.axhline(y=0, color='gray', linewidth=0.8)
        ax.legend(); ax.grid(True, alpha=0.3, axis='y')

        # 5. Cube PC1 vs Confidence
        ax = axes[1, 1]
        if 'PC1' in cube_pcs:
            pc1 = cube_pcs['PC1']['pc_values']
            conf = cube_results['confidences']
            ax.scatter(pc1, conf, alpha=0.2, s=3, c='#3498db')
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
            ax.scatter(pc1, conf, alpha=0.2, s=3, c='#e74c3c')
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

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # v3: PC-pair interaction plots
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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
                    ax.hist(pca_result[:, i], bins=50, color='#3498db', alpha=0.7, density=True)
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

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # v3: Results summary image
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def plot_results_summary(self, cube_results: Dict, flat_results: Dict,
                              cube_multi_pc: Dict, flat_multi_pc: Dict,
                              output_dir: Path):
        """Single-page results summary suitable for a report."""
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle('CICIDS2017 Cube Bottleneck Experiment v3 - Results Summary',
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
        ax.bar(x - 0.2, cube_vals, 0.35, label='Cube', color='#3498db')
        ax.bar(x + 0.2, flat_vals, 0.35, label='Flat', color='#e74c3c')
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
            ax.bar(x - w/2, c_corrs, w, label='Cube', color='#3498db', edgecolor='black')
            ax.bar(x + w/2, f_corrs, w, label='Flat', color='#e74c3c', edgecolor='black')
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
            colors_arr = np.where(correct, '#2ecc71', '#e74c3c')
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
            ax.bar(x - w/2, c_d, w, label='Cube', color='#3498db', edgecolor='black')
            ax.bar(x + w/2, f_d, w, label='Flat', color='#e74c3c', edgecolor='black')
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


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           MAIN EXPERIMENT                                  â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def main():
    """Run the complete v3 experiment with multi-PC analysis."""

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # INITIALIZATION
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    config = ExperimentConfig()
    logger = ExperimentLogger(config)

    logger.banner("CUBE BOTTLENECK IDS - CICIDS2017 EXPERIMENT v3 (Multi-PC)")

    logger.info(f"Output directory: {logger.run_dir}")
    logger.info(f"Random seed: {config.random_seed}")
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

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 1: LOAD DATA
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("DATA LOADING"):
        loader = CICIDS2017Loader(config, logger)
        if not loader.check_dataset_exists():
            logger.info("Dataset not found. Attempting automatic download...")
            loader.download_dataset()
        df_raw = loader.load_raw_data()
        X_raw, y_raw = loader.clean_data(df_raw)

        class_dist = loader.get_class_distribution(y_raw)
        logger.metrics['data']['class_distribution'] = class_dist
        logger.metrics['data']['total_samples'] = len(y_raw)
        logger.metrics['data']['n_features'] = X_raw.shape[1]
        logger.metrics['data']['n_classes'] = len(loader.label_encoder.classes_)

        # Show class distribution
        rows = []
        for cls_name, count in sorted(class_dist.items(), key=lambda x: -x[1]):
            pct = 100 * count / len(y_raw)
            rows.append([cls_name[:30], f"{count:,}", f"{pct:.2f}%"])
        logger.table(["Class", "Count", "Pct"], rows, title="Class Distribution")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 2: PREPARE DATA
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("DATA PREPARATION (NO LEAKAGE)"):
        preparer = DataPreparer(config, logger)
        splits = preparer.create_splits(X_raw, y_raw, loader.label_encoder)

        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(splits['X_train']), torch.LongTensor(splits['y_train'])),
            batch_size=config.batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(splits['X_val']), torch.LongTensor(splits['y_val'])),
            batch_size=config.batch_size, shuffle=False, num_workers=0
        )
        test_loader = DataLoader(
            TensorDataset(torch.FloatTensor(splits['X_test']), torch.LongTensor(splits['y_test'])),
            batch_size=config.batch_size, shuffle=False, num_workers=0
        )

        num_classes = splits['n_classes']
        class_names = loader.label_encoder.classes_.tolist()

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 3: TRAIN CUBE MODEL (with live vis)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("TRAINING CUBE BOTTLENECK"):
        cube_model = CubeBottleneckNet(num_classes=num_classes, cube_size=config.cube_size,
                                        dropout=config.dropout_rate)
        cube_trainer = Trainer(config, logger, device)
        cube_model = cube_trainer.train(cube_model, train_loader, val_loader, "Cube (4x4x4)")
        logger.metrics['training']['cube'] = cube_trainer.history

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 4: TRAIN FLAT BASELINE (with live vis)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("TRAINING FLAT BASELINE"):
        flat_model = FlatBaselineNet(num_classes=num_classes,
                                      input_features=config.grid_height * config.grid_width,
                                      bottleneck_size=config.cube_size ** 3,
                                      dropout=config.dropout_rate)
        flat_trainer = Trainer(config, logger, device)
        flat_model = flat_trainer.train(flat_model, train_loader, val_loader, "Flat (64)")
        logger.metrics['training']['flat'] = flat_trainer.history

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 5: EVALUATION
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("TEST SET EVALUATION"):
        evaluator = Evaluator(config, logger, device)

        logger.info("Evaluating Cube model...")
        cube_results = evaluator.evaluate(cube_model, test_loader, class_names)

        logger.info("")
        logger.info("Evaluating Flat model...")
        flat_results = evaluator.evaluate(flat_model, test_loader, class_names)

        logger.metrics['evaluation']['cube'] = {
            'accuracy': cube_results['accuracy'], 'precision': cube_results['precision'],
            'recall': cube_results['recall'], 'f1': cube_results['f1']
        }
        logger.metrics['evaluation']['flat'] = {
            'accuracy': flat_results['accuracy'], 'precision': flat_results['precision'],
            'recall': flat_results['recall'], 'f1': flat_results['f1']
        }

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 6: MULTI-PC ANALYSIS (v3 CORE)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("MULTI-PC DIFFICULTY ANALYSIS (PC1-PC5)"):
        logger.info("Analysing Cube model (PC1-PC5)...")
        cube_multi_pc = evaluator.analyse_multi_pc(cube_results)

        logger.info("")
        logger.info("Analysing Flat model (PC1-PC5)...")
        flat_multi_pc = evaluator.analyse_multi_pc(flat_results)

        # Save to metrics (strip numpy arrays for JSON)
        def _serialise_pc(analysis):
            out = {}
            for k, v in analysis.items():
                if k in ('pca_result',):
                    continue  # skip large arrays
                if isinstance(v, dict):
                    inner = {}
                    for kk, vv in v.items():
                        if isinstance(vv, np.ndarray):
                            continue
                        inner[kk] = vv
                    out[k] = inner
                elif isinstance(v, np.ndarray):
                    continue
                else:
                    out[k] = v
            return out

        logger.metrics['multi_pc_analysis']['cube'] = _serialise_pc(cube_multi_pc)
        logger.metrics['multi_pc_analysis']['flat'] = _serialise_pc(flat_multi_pc)

        # Intermediate save
        logger.save_metrics("metrics_intermediate.json")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STAGE 7: VISUALISATIONS (v3 COMPREHENSIVE)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("GENERATING VISUALISATIONS"):
        viz = MultiPCVisualiser(config, logger)

        # Training curves
        viz.plot_training_history(cube_trainer.history, logger.run_dir, "Cube (4x4x4)")
        viz.plot_training_history(flat_trainer.history, logger.run_dir, "Flat (64)")

        # Individual PC analysis (one plot per PC per model)
        logger.info("Generating per-PC analysis plots (Cube)...")
        viz.plot_individual_pc_analysis(cube_results, cube_multi_pc, logger.run_dir, "Cube Bottleneck")

        logger.info("Generating per-PC analysis plots (Flat)...")
        viz.plot_individual_pc_analysis(flat_results, flat_multi_pc, logger.run_dir, "Flat Baseline")

        # Multi-PC dashboards
        logger.info("Generating multi-PC dashboards...")
        viz.plot_multi_pc_dashboard(cube_results, cube_multi_pc, logger.run_dir, "Cube Bottleneck")
        viz.plot_multi_pc_dashboard(flat_results, flat_multi_pc, logger.run_dir, "Flat Baseline")

        # PC-pair interaction plots
        logger.info("Generating PC-pair interaction plots...")
        viz.plot_pc_pairs(cube_results, cube_multi_pc, logger.run_dir, "Cube Bottleneck")
        viz.plot_pc_pairs(flat_results, flat_multi_pc, logger.run_dir, "Flat Baseline")

        # Model comparison
        logger.info("Generating model comparison...")
        viz.plot_model_comparison(cube_results, flat_results, cube_multi_pc, flat_multi_pc, logger.run_dir)

        # Results summary
        logger.info("Generating results summary...")
        viz.plot_results_summary(cube_results, flat_results, cube_multi_pc, flat_multi_pc, logger.run_dir)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # FINAL SUMMARY
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    with logger.stage("FINAL SUMMARY"):
        logger.info("")
        logger.info("=" * 60)
        logger.info("  EXPERIMENT RESULTS (v3 Multi-PC)")
        logger.info("=" * 60)

        acc_cube = cube_results['accuracy'] * 100
        acc_flat = flat_results['accuracy'] * 100
        acc_diff = acc_cube - acc_flat

        logger.info(f"  Cube Accuracy:      {acc_cube:6.2f}%")
        logger.info(f"  Flat Accuracy:      {acc_flat:6.2f}%")
        logger.info(f"  Difference:         {acc_diff:+6.2f}%")
        logger.info(f"  Cube F1:            {cube_results['f1']*100:6.2f}%")
        logger.info(f"  Flat F1:            {flat_results['f1']*100:6.2f}%")

        logger.info("")
        logger.info("  PC Difficulty Correlations (Cube):")
        cube_pcs = cube_multi_pc.get('pc_analyses', {})
        for pc_name, analysis in cube_pcs.items():
            r = analysis['corr_pearson']
            p = analysis['p_pearson']
            d = analysis['cohens_d']
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            logger.info(f"    {pc_name}: r={r:+.4f} {sig}  d={d:+.4f}  {analysis['interpretation']}")

        logger.info("")
        strongest = cube_multi_pc.get('strongest_pc')
        if strongest:
            logger.success(f"CONCLUSION: {strongest} has strongest difficulty signal "
                          f"(r={cube_multi_pc['strongest_corr']:+.4f})")
        else:
            logger.warning("CONCLUSION: No PC showed significant difficulty correlation")

        # Save final metrics
        logger.save_metrics()

        # Save models
        torch.save(cube_model.state_dict(), logger.run_dir / 'cube_model.pt')
        torch.save(flat_model.state_dict(), logger.run_dir / 'flat_model.pt')
        logger.success("Models saved")

        # List all generated files
        logger.info("")
        logger.info("Generated files:")
        for f in sorted(logger.run_dir.iterdir()):
            size_kb = f.stat().st_size / 1024
            logger.detail(f"{f.name} ({size_kb:.0f} KB)")

        logger.info("")
        logger.info(f"Total runtime: {logger.elapsed()}")
        logger.info(f"All results saved to: {logger.run_dir}")

    return {
        'cube_results': cube_results,
        'flat_results': flat_results,
        'cube_multi_pc': cube_multi_pc,
        'flat_multi_pc': flat_multi_pc,
        'output_dir': logger.run_dir
    }


# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
# â•‘                           ENTRY POINT                                      â•‘
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

if __name__ == "__main__":
    print("""
======================================================================
  CUBE BOTTLENECK INTRUSION DETECTION SYSTEM  v3
  CICIDS2017 Experiment - Multi-PC Analysis (PC1 through PC5)

  PhD Research: Compression as Analytical Instrument
  Birkbeck University of London

  v3 Features:
    - Analyses PC1, PC2, PC3, PC4, PC5 individually
    - Live training visualisations saved each epoch
    - Enhanced statistics: Mann-Whitney, KS test, Cohen's d
    - PC pair interaction plots
    - Comprehensive results dashboard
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
