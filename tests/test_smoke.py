"""CPU smoke test on synthetic data (no real ECG needed).

Every training setting of the report is built from its command-line flags, makes its changed copy x' of a small random
batch at full strength and takes one training step with finite losses. Two short end-to-end runs of
`python -m ecgfp.train` on tiny synthetic arrays check the data path and the output files, and the two-level bootstrap
runs on synthetic predictions.

    python -m pytest tests -q
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from ecgfp import train as T
from ecgfp.bootstrap import two_level
from ecgfp.perturb import methods as PM

# the training settings of the report: flags after --input-fs 250
SETTINGS = {
    "plain": [],
    "std": ["--aug", "std"],
    "rand-phase": ["--aug", "rand", "--family", "phase", "--level", "0.226452"],
    "rand-magnitude": ["--aug", "rand", "--family", "magnitude", "--level", "1.80879"],
    "rand-both": ["--aug", "rand", "--family", "both", "--level", "0.697587", "--both-ref", "0.226452,1.80879"],
    "wavelet-mag-rand": ["--aug", "wavelet-mag-rand", "--level", "0.669"],
    "wavelet-rand": ["--aug", "wavelet-rand", "--level", "1"],
    "wavelet-both-rand": ["--aug", "wavelet-both-rand", "--level", "0.395"],
    "wavelet-mag": ["--aug", "wavelet-mag", "--level", "0.669"],
    "wavelet": ["--aug", "wavelet", "--level", "1"],
    "wavelet-both": ["--aug", "wavelet-both", "--level", "0.395"],
    "phaseat": ["--aug", "phaseat"],
    "pgd": ["--aug", "pgd", "--level", "3.33"],
}
B, N_CLASSES, T_SAMPLES = 4, 5, 5000
CPU = torch.device("cpu")


def config(flags):
    a = T.build_parser().parse_args(["--data", "unused", "--out", "unused", "--input-fs", "250", *flags])
    return T.config_from_args(a)


@pytest.mark.parametrize("name", list(SETTINGS))
def test_setting_builds_and_steps(name):
    torch.manual_seed(0)
    cfg = config(SETTINGS[name])
    model = T.build_model(cfg, N_CLASSES)
    x = torch.randn(B, 12, T_SAMPLES)
    y = (torch.rand(B, N_CLASSES) < 0.3).float()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    if cfg.get("aug") is None:     # plain training: one ERM step
        logits = model(x)
        assert logits.shape == (B, N_CLASSES)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        return
    norm = PM.Norm(-0.78, 235.59)
    method = PM.build(cfg["aug"], norm, 0, CPU, False)
    s = PM.strength(cfg["aug"], 11)     # after warm-up and ramp
    assert s == 1.0
    x2 = method(model, x, y, s)
    assert x2.shape == x.shape
    assert torch.isfinite(x2).all()
    assert not torch.equal(x2, x)
    assert model.training               # attacks restore the training mode
    stats = PM.EpochStats(CPU)
    loss = PM.train_step(model, method, x, y, loss_fn, opt, scaler, False, s, stats, norm, lam=cfg["aug"]["lam"])
    scaler.step(opt)
    scaler.update()
    row = stats.row(method)
    assert torch.isfinite(loss)
    assert np.isfinite(row["train_loss_clean"]) and np.isfinite(row["train_loss_aug"])


def write_arrays(folder, n_train=8, n_val=4, seed=0):
    """Tiny synthetic arrays in the format ECGArrayDataset reads."""
    rng = np.random.default_rng(seed)
    classes = [f"C{i}" for i in range(N_CLASSES)]
    n = n_train + n_val
    np.save(folder / "ptbxl_x.npy", rng.normal(0, 200, (n, 12, T_SAMPLES)).astype(np.int16))
    labels = [json.dumps([c for c in classes if rng.random() < 0.4]) for _ in range(n)]
    pd.DataFrame(dict(x_index=np.arange(n), kept=True, split=["train"] * n_train + ["val"] * n_val,
                      classes=labels)).to_parquet(folder / "ptbxl_meta.parquet")
    (folder / "norm_stats.json").write_text(json.dumps(dict(mean_uV=0.0, std_uV=200.0)))
    (folder / "classes.json").write_text(json.dumps(dict(model_classes=[dict(name=c) for c in classes])))


@pytest.mark.parametrize("flags", [[], ["--aug", "wavelet", "--level", "1", "--warmup-epochs", "0", "--ramp-epochs", "1"]])
def test_cli_end_to_end(tmp_path, flags):
    data, out = tmp_path / "arrays", tmp_path / "run"
    data.mkdir()
    write_arrays(data)
    T.main(["--data", str(data), "--out", str(out), "--input-fs", "250", "--epochs", "2", "--batch-size", "4",
            "--workers", "0", *flags])
    log = json.loads((out / "train_log.json").read_text())
    assert (out / "best.pt").exists()
    assert len(log["val_curve"]) == 2 and log["n_train"] == 8 and log["n_select"] == 4
    assert all(np.isfinite(r["train_loss"]) for r in log["val_curve"])
    if flags:
        assert log["val_curve"][0]["aug_strength"] == 1.0 and np.isfinite(log["val_curve"][0]["train_loss_aug"])


def test_two_level():
    rng = np.random.default_rng(0)
    allc = [f"C{i}" for i in range(4)]
    y = (rng.random((300, 4)) < 0.3).astype(np.float32)

    def run(shift):
        return {"t": (y, y * shift + rng.random(y.shape), allc, allc)}
    delta, (lo, hi) = two_level([run(0.2), run(0.2)], [run(0.6), run(0.6)], "t")
    assert np.isfinite([delta, lo, hi]).all() and lo <= hi and delta > 0
