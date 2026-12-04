"""CPU smoke test on synthetic data (no real ECG needed).

Every training setting of the report is built from its command line with the default strengths, and its cfg_hash must
equal the hash of the report's run, also with every strength typed out. Each setting makes its changed copy x' of a small
random batch at full strength and takes one training step with finite losses. Two short end-to-end runs of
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

# the training settings of the report, with the default input rate and strengths
SETTINGS = {
    "plain": [],
    "std": ["--aug", "std"],
    "rand-phase": ["--aug", "rand", "--family", "phase"],
    "rand-magnitude": ["--aug", "rand", "--family", "magnitude"],
    "rand-both": ["--aug", "rand", "--family", "both"],
    "wavelet-mag-rand": ["--aug", "wavelet-mag-rand"],
    "wavelet-rand": ["--aug", "wavelet-rand"],
    "wavelet-both-rand": ["--aug", "wavelet-both-rand"],
    "wavelet-mag": ["--aug", "wavelet-mag"],
    "wavelet": ["--aug", "wavelet"],
    "wavelet-both": ["--aug", "wavelet-both"],
    "phaseat": ["--aug", "phaseat"],
    "pgd": ["--aug", "pgd"],
}
# the same settings with the input rate and every strength typed out
EXPLICIT = {
    "plain": ["--input-fs", "250"],
    "std": ["--input-fs", "250", "--aug", "std"],
    "rand-phase": ["--input-fs", "250", "--aug", "rand", "--family", "phase", "--level", "0.226452"],
    "rand-magnitude": ["--input-fs", "250", "--aug", "rand", "--family", "magnitude", "--level", "1.80879"],
    "rand-both": ["--input-fs", "250", "--aug", "rand", "--family", "both", "--level", "0.697587", "--both-ref",
                  "0.226452,1.80879"],
    "wavelet-mag-rand": ["--input-fs", "250", "--aug", "wavelet-mag-rand", "--level", "0.669"],
    "wavelet-rand": ["--input-fs", "250", "--aug", "wavelet-rand", "--level", "1"],
    "wavelet-both-rand": ["--input-fs", "250", "--aug", "wavelet-both-rand", "--level", "0.395"],
    "wavelet-mag": ["--input-fs", "250", "--aug", "wavelet-mag", "--level", "0.669"],
    "wavelet": ["--input-fs", "250", "--aug", "wavelet", "--level", "1"],
    "wavelet-both": ["--input-fs", "250", "--aug", "wavelet-both", "--level", "0.395"],
    "phaseat": ["--input-fs", "250", "--aug", "phaseat"],
    "pgd": ["--input-fs", "250", "--aug", "pgd", "--level", "3.33"],
}
# first 8 hex characters of the cfg_hash of each setting's runs in the report
CFG_HASH = {"plain": "20c91e72", "std": "05180b0a", "rand-phase": "5d58909b", "rand-magnitude": "4341dc9d",
            "rand-both": "46490d17", "wavelet-mag-rand": "b03c9aa9", "wavelet-rand": "d9fe01e6",
            "wavelet-both-rand": "7402e1fc", "wavelet-mag": "164a3392", "wavelet": "5aaacd10", "wavelet-both": "dab1ae82",
            "phaseat": "bc77114d", "pgd": "46a7beea"}
B, N_CLASSES, T_SAMPLES = 4, 5, 5000
CPU = torch.device("cpu")


def config(flags):
    a = T.build_parser().parse_args(["--data", "unused", "--out", "unused", *flags])
    return T.config_from_args(a)


@pytest.mark.parametrize("name", list(SETTINGS))
def test_defaults_are_the_reports_settings(name):
    assert T.cfg_hash(config(SETTINGS[name]))[:8] == CFG_HASH[name]
    assert T.cfg_hash(config(EXPLICIT[name]))[:8] == CFG_HASH[name]


def test_explicit_level_still_works():
    assert config(["--aug", "wavelet", "--level", "0.5"])["aug"]["level"] == 0.5
    cfg = config(["--aug", "rand", "--family", "both", "--level", "0.3", "--both-ref", "0.2,1.5"])["aug"]
    assert (cfg["level"], cfg["both_ref"]) == (0.3, [0.2, 1.5])
    assert config(["--input-fs", "500"])["input_fs"] == 500


@pytest.mark.parametrize("flags", list(SETTINGS.values()) + [["--aug", "wavelet", "--level", "0.5"]],
                         ids=list(SETTINGS) + ["wavelet-explicit-level"])
def test_setting_builds_and_steps(flags):
    torch.manual_seed(0)
    cfg = config(flags)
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


@pytest.mark.parametrize("flags", [[], ["--aug", "wavelet", "--warmup-epochs", "0", "--ramp-epochs", "1"]])
def test_cli_end_to_end(tmp_path, flags):
    data, out = tmp_path / "arrays", tmp_path / "run"
    data.mkdir()
    write_arrays(data)
    T.main(["--data", str(data), "--out", str(out), "--epochs", "2", "--batch-size", "4", "--workers", "0", *flags])
    log = json.loads((out / "train_log.json").read_text())
    assert (out / "best.pt").exists()
    assert len(log["val_curve"]) == 2 and log["n_train"] == 8 and log["n_select"] == 4
    assert log["config"]["input_fs"] == 250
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
