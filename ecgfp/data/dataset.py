"""Minimal torch Dataset over the built int16 uV arrays.

x = (int16 uV - mean) / std with the global PTB-XL-train mean/std from norm_stats.json,
float32, shape (12, 5000). y = float32 multi-hot over `classes`.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ECGArrayDataset(Dataset):
    def __init__(self, out_dir, dataset_name, split=None, classes=None):
        out_dir = Path(out_dir)
        meta = pd.read_parquet(out_dir / f"{dataset_name}_meta.parquet")
        meta = meta[meta.kept]
        if split is not None:
            meta = meta[meta.split == split]
        self.meta = meta.reset_index(drop=True)
        if classes is None:
            classes = [c["name"] for c in json.loads((out_dir / "classes.json").read_text())["model_classes"]]
        self.classes = list(classes)

        stats = json.loads((out_dir / "norm_stats.json").read_text())
        self.mean, self.std = float(stats["mean_uV"]), float(stats["std_uV"])
        self.x = np.load(out_dir / f"{dataset_name}_x.npy", mmap_mode="r")
        self.rows = self.meta.x_index.to_numpy()

        pos = {c: i for i, c in enumerate(self.classes)}
        self.y = np.zeros((len(self.meta), len(self.classes)), dtype=np.float32)
        for i, cl in enumerate(self.meta.classes):
            for c in json.loads(cl):
                if c in pos:
                    self.y[i, pos[c]] = 1.0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = (np.asarray(self.x[self.rows[i]], dtype=np.float64) - self.mean) / self.std
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(self.y[i])

    def inverse(self, x):
        """Standardized tensor/array -> millivolts."""
        return (x * self.std + self.mean) / 1000.0

    def subset(self, idx):
        """A view restricted to positions `idx` (meta, labels and array rows stay aligned)."""
        idx = np.asarray(idx, dtype=np.int64)
        view = copy.copy(self)
        view.meta = self.meta.iloc[idx].reset_index(drop=True)
        view.rows, view.y = self.rows[idx], self.y[idx]
        return view
