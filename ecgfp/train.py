"""Training of xresnet1d50 with one training setting, keeping the epoch with the best selection AUROC.

    python -m ecgfp.train --data data/arrays --out runs/plain-s0 --input-fs 250 --seed 0
    python -m ecgfp.train --data data/arrays --out runs/wavelet-s0 --input-fs 250 --aug wavelet --level 1 --seed 0
    python -m ecgfp.train --data data/arrays --out runs/local-cpsc-f0 --input-fs 250 --train-on cpsc --cv-fold 0

The command line of every training setting of the report is listed in README.md.

PTB-XL (default): train on folds 1-8, select the epoch with the best macro-AUROC on fold 9
(over model classes with >= 1 val positive); classes = classes.json model_classes.
Oracle, the local model (--train-on cpsc|georgia|chapman|ningbo|code15, --data = arrays that hold that dataset):
KFold(5, shuffle, random_state=0) over the dataset's kept records; fold k is the test set; a fixed 10% (seed 0) of the
other four folds selects the epoch; classes = that pair's evaluation classes. Target data never drives PTB-XL selection.

Inputs are the stored 500 Hz int16 uV records, standardized with the global PTB-XL-train
mean/std (ECGArrayDataset).
--input-fs 250 / 100 decimates inside the model (anti-alias FIR + stride 2 / 5); the data stay 500 Hz.
Recipe: BCEWithLogits, AdamW (lr 1e-3, wd 1e-2), OneCycleLR, 50 epochs, batch 128,
fp16 autocast + GradScaler on GPU, no augmentation, full 10-s inputs.
Writes <out>/best.pt and <out>/train_log.json (configuration, cfg_hash, per-epoch curve).

--aug <method> trains with 0.5 BCE(x) + 0.5 BCE(x') instead (ecgfp/perturb/methods.py); its settings go into the
config under the key "aug" (absent for --aug none, so plain training keeps its config and cfg_hash and runs the
unchanged code path).
"""
import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from ecgfp.data.dataset import ECGArrayDataset
from ecgfp.metrics import auroc
from ecgfp.models.xresnet1d import n_params, xresnet1d50
from ecgfp.perturb import methods as PM

REPO = Path(__file__).resolve().parent.parent
N_FOLDS, SEL_FRAC, SPLIT_SEED, SUBSET_SEED = 5, 0.10, 0, 0
ARCHS = ("xresnet1d50",)      # --arch
DEFAULT_WIDTHS = "64,64,64,64"


# ----------------------------------------------------------------------------- config
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with *_x.npy, *_meta.parquet, classes.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input-fs", type=int, default=250, choices=[500, 250, 100],
                    help="model input rate (default 250 Hz, the report's)")
    ap.add_argument("--harmonize", default="none", choices=["none"],
                    help="input pipeline at load time (none: the stored records); recorded in the config")
    ap.add_argument("--arch", default="xresnet1d50", choices=ARCHS, help="the network; recorded in the config")
    ap.add_argument("--train-on", default="ptbxl", choices=["ptbxl", "cpsc", "georgia", "chapman", "ningbo", "code15"])
    ap.add_argument("--cv-fold", type=int, default=None, help="oracle test fold 0-4 (oracles only)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--widths", default=DEFAULT_WIDTHS,
                    help="xresnet1d50: bottleneck widths per stage; benchmark 64,64,64,64; fastai 64,128,256,512")
    ap.add_argument("--max-records", type=int, default=None, help="cap on training records (smoke runs)")
    ap.add_argument("--max-eval-records", type=int, default=None,
                    help="cap on selection and evaluation records per set (smoke runs)")
    ap.add_argument("--n-boot", type=int, default=1000,
                    help="bootstrap resamples of the evaluation; recorded in the config")
    ap.add_argument("--deterministic", type=int, default=1, choices=[0, 1], help="cudnn deterministic")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: cpus - 1, max 8)")
    # training perturbations: ecgfp/perturb/methods.py; hashed under config["aug"]
    ap.add_argument("--aug", default="none", choices=PM.AUG_CHOICES, help="training perturbation (none = ERM)")
    ap.add_argument("--family", default=None, choices=PM.FAMILIES, help="--aug rand: spectral family")
    ap.add_argument("--level", type=float, default=None,
                    help="budget; default = the report's strength: rand = family knob (rad, dB, or s for 'both'; "
                         "phase 0.226452, magnitude 1.80879, both 0.697587); pgd eps uV (3.33); phaseat eps rad "
                         "(pi/12); wavelet, wavelet-rand scale s (1); wavelet-mag, wavelet-mag-rand scale s (0.669); "
                         "wavelet-both, wavelet-both-rand common multiple c (0.395)")
    ap.add_argument("--both-ref", default=None, help="--family both: 'eps_ref_rad,db_ref_dB' (the 10%%-RMS levels; "
                                                     "default 0.226452,1.80879)")
    ap.add_argument("--attack-steps", type=int, default=PM.DEFAULT_STEPS)
    ap.add_argument("--warmup-epochs", type=int, default=PM.DEFAULT_WARMUP,
                    help="attacks and the random draws (wavelet-rand, wavelet-mag-rand, wavelet-both-rand): epochs "
                         "without x'")
    ap.add_argument("--ramp-epochs", type=int, default=PM.DEFAULT_RAMP,
                    help="attacks and the random draws: linear budget ramp")
    return ap


def config_from_args(a):
    """Everything that defines a run except the seed and the paths (hashed into cfg_hash)."""
    if (a.train_on == "ptbxl") != (a.cv_fold is None):
        raise SystemExit("--cv-fold is required for an oracle (--train-on other than ptbxl) and not allowed for ptbxl")
    if a.cv_fold is not None and not 0 <= a.cv_fold < N_FOLDS:
        raise SystemExit(f"--cv-fold must be in 0..{N_FOLDS - 1}")
    cfg = dict(model=a.arch, input_fs=a.input_fs,
               harmonize=a.harmonize, train_on=a.train_on, cv_fold=a.cv_fold, epochs=a.epochs,
               batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay, max_records=a.max_records,
               max_eval_records=a.max_eval_records, n_boot=a.n_boot, deterministic=a.deterministic)
    if a.arch == "xresnet1d50":    # the only --arch here
        cfg["widths"] = [int(w) for w in a.widths.split(",")]
    opts = (a.family, a.level, a.both_ref, a.attack_steps, a.warmup_epochs, a.ramp_epochs)
    aug = PM.aug_config(a.aug, *opts)
    if aug is not None:  # --aug none adds nothing: the plain-training config (and cfg_hash) is unchanged
        cfg["aug"] = aug
    return cfg


def cfg_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- provenance
def git_head():
    """ECGFP_GIT_HEAD if set, else `git` here."""
    if os.environ.get("ECGFP_GIT_HEAD"):
        return os.environ["ECGFP_GIT_HEAD"]
    try:
        run = lambda *c: subprocess.run(["git", "-C", str(REPO), *c], capture_output=True, text=True,
                                        check=True, timeout=60).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except Exception:
        return "unknown"


def code_sha256():
    """sha256 over every ecgfp/**/*.py (path + bytes), so uncommitted code is still traceable."""
    h = hashlib.sha256()
    for p in sorted((REPO / "ecgfp").rglob("*.py")):
        h.update(str(p.relative_to(REPO)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def run_info():
    cuda = torch.cuda.is_available()
    return dict(git_head=git_head(), code_sha256=code_sha256(), host=platform.node(),
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if cuda else None, numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__,
                gpu=torch.cuda.get_device_name(0) if cuda else None)


# ----------------------------------------------------------------------------- data
def load_classes(data, train_on):
    cj = json.loads((Path(data) / "classes.json").read_text())
    if train_on == "ptbxl":
        return [c["name"] for c in cj["model_classes"]]
    return list(cj["eval"][train_on]["classes"])


def oracle_split(n, k):
    """(train, select, test) positions for oracle fold k over n kept records.

    test = fold k of KFold(5, shuffle=True, random_state=0); select = a fixed 10% (seed 0) of
    the remaining records; train = the rest. Independent of the training seed.
    """
    rest, test = list(KFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED).split(np.arange(n)))[k]
    perm = np.random.default_rng(SPLIT_SEED).permutation(rest)
    n_sel = int(round(SEL_FRAC * len(rest)))
    return np.sort(perm[n_sel:]), np.sort(perm[:n_sel]), np.sort(test)


def subsample(ds, n):
    """A fixed (seed 0) random subset of at most n records; ds itself if n is None."""
    if n is None or n >= len(ds):
        return ds
    return ds.subset(np.sort(np.random.default_rng(SUBSET_SEED).choice(len(ds), n, replace=False)))


def prepare(ds, cfg, cap):
    """Cap the record count (harmonize none: the stored records as they are)."""
    ds = subsample(ds, cap)
    return ds


def train_sets(cfg, data):
    """-> (classes, training set, model-selection set)."""
    classes = load_classes(data, cfg["train_on"])
    if cfg["train_on"] == "ptbxl":
        tr = ECGArrayDataset(data, "ptbxl", "train", classes)
        sel = ECGArrayDataset(data, "ptbxl", "val", classes)
    else:
        full = ECGArrayDataset(data, cfg["train_on"], None, classes)
        i_tr, i_sel, _ = oracle_split(len(full), cfg["cv_fold"])
        tr, sel = full.subset(i_tr), full.subset(i_sel)
    return classes, prepare(tr, cfg, cfg["max_records"]), prepare(sel, cfg, cfg["max_eval_records"])


# ----------------------------------------------------------------------------- model
def build_model(cfg, n_classes):
    """The network of a config."""
    return xresnet1d50(n_classes, input_fs=cfg["input_fs"], widths=tuple(cfg["widths"]))


def describe_model(cfg):
    """One line for the log."""
    return f"xresnet1d50 widths {cfg['widths']} input_fs {cfg['input_fs']}"


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def default_workers():
    return max(0, min(8, (os.cpu_count() or 1) - 1))


@torch.no_grad()
def predict(model, ds, device, batch_size=256, workers=0, stats=None):
    """Sigmoid probabilities (N, C) as float32 numpy, in dataset order.

    Each batch runs under fp16 autocast on a GPU. If any logit of a batch is NaN (an fp16 overflow inside the
    network, fp16 holding at most 65,504, turns into NaN), THAT batch is recomputed with autocast disabled (fp32) and the
    fp32 logits are used; if a logit is still NaN, FloatingPointError is raised. A +-inf logit is not a trigger: it gives
    the probability exactly 1 / 0 (as fp32 gives for any logit that large). A batch without a NaN logit takes the plain
    autocast forward pass. On the CPU the first pass is already fp32 (autocast disabled), so a NaN logit there raises.
    stats (a dict, optional) is set to dict(n_recomputed_fp32 = records of the recomputed batches, n_batches_recomputed);
    the return value stays the array."""
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda")
    out, n_records, n_batches = [], 0, 0
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        if torch.isnan(logits).any():                  # this batch again in fp32
            with torch.autocast(device.type, enabled=False):
                logits = model(x.float())
            bad = int(torch.isnan(logits).any(dim=1).sum())
            if bad:
                raise FloatingPointError(f"predict: {bad} of {len(x)} records of a batch have NaN logits in fp32 too; "
                                         "nothing is scored")
            n_records, n_batches = n_records + len(x), n_batches + 1
        out.append(torch.sigmoid(logits.float()).cpu())
    if stats is not None:
        stats.update(n_recomputed_fp32=n_records, n_batches_recomputed=n_batches)
    return torch.cat(out).numpy()


def selection_auroc(y, p):
    """Macro-AUROC over classes with >= 1 positive and >= 1 negative; -> (value, n_classes)."""
    a = auroc(y, p)
    ok = ~np.isnan(a)
    return (float(a[ok].mean()) if ok.any() else float("nan")), int(ok.sum())


def bce(y, p, eps=1e-7):
    p = np.clip(p.astype(np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------------------- training
def train(cfg, seed, data, out, workers=None):
    """Train, keep the best epoch by selection-set macro-AUROC, write best.pt and train_log.json."""
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    workers = default_workers() if workers is None else workers
    seed_everything(seed, cfg["deterministic"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    t0 = time.time()
    classes, tr, sel = train_sets(cfg, data)
    t_data = time.time() - t0
    print(f"[data] train {len(tr)}  select {len(sel)}  classes {len(classes)}  harmonize "
          f"{cfg['harmonize']}  ({t_data:.1f} s)", flush=True)

    model = build_model(cfg, len(classes))
    model = model.to(device)
    dl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True,
                    drop_last=len(tr) > cfg["batch_size"],
                    num_workers=workers, pin_memory=amp, persistent_workers=workers > 0,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(dl))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loss_fn = nn.BCEWithLogitsLoss()
    print(f"[model] {describe_model(cfg)}  params {n_params(model):,}  device {device}  amp {amp}  steps/epoch {len(dl)}",
          flush=True)
    aug, norm = None, None
    if cfg.get("aug"):  # x' per batch on the device; seeded independently of the data order and init
        norm = PM.Norm(tr.mean, tr.std)
        aug = PM.build(cfg["aug"], norm, seed, device, amp)
        print(f"[aug] {PM.describe(cfg['aug'])}  objective {cfg['aug']['lam']} BCE(x) + "
              f"{1 - cfg['aug']['lam']} BCE(x')", flush=True)

    curve, best, best_epoch = [], -np.inf, None
    if amp:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, loss_sum, n_seen = time.time(), torch.zeros((), device=device), 0
        if aug is not None:
            strength, astats = PM.strength(cfg["aug"], epoch), PM.EpochStats(device)
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if aug is None:  # plain training: the unchanged code path
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x)
                loss = loss_fn(logits.float(), y)
                lr_used = opt.param_groups[0]["lr"]
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
            else:
                lr_used = opt.param_groups[0]["lr"]
                loss = PM.train_step(model, aug, x, y, loss_fn, opt, scaler, amp, strength, astats, norm,
                                     lam=cfg["aug"]["lam"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach() * len(x)
            n_seen += len(x)
        train_loss = float(loss_sum) / max(n_seen, 1)  # float() synchronizes the GPU
        t_train = time.time() - t0

        t0 = time.time()
        p = predict(model, sel, device, workers=workers)
        val_auroc, n_val_classes = selection_auroc(sel.y, p)
        t_val = time.time() - t0
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=bce(sel.y, p), val_macro_auroc=val_auroc,
                   n_val_classes=n_val_classes, lr_last_step=lr_used,
                   t_train_s=round(t_train, 2), t_val_s=round(t_val, 2))
        if aug is not None:  # monitoring (plain-training rows keep their fields only)
            row.update(aug_strength=strength, t_step_s=round(t_train / max(len(dl), 1), 4), **astats.row(aug))
            fb = astats.first or {}
            nan = float("nan")
            print(f"[aug {epoch:3d}] strength {strength:.2f}  loss clean {row['train_loss_clean']:.4f} aug "
                  f"{row['train_loss_aug'] if row['train_loss_aug'] is not None else nan:.4f}  first batch: "
                  f"aligned RMS median {fb.get('fb_aligned_rms_median', nan):.4f}  eval-loss increase "
                  f"{fb.get('fb_eval_loss_increase', nan):+.4f}  {row['t_step_s']:.3f} s/step", flush=True)
        curve.append(row)
        improved = best_epoch is None or val_auroc > best
        if improved:
            best, best_epoch = val_auroc, epoch
            torch.save(dict(model=model.state_dict(), epoch=epoch, config=cfg, seed=seed, classes=classes,
                            val_macro_auroc=val_auroc), out / "best.pt")
        print(f"[epoch {epoch:3d}] loss {train_loss:.4f}  val_loss {row['val_loss']:.4f}  "
              f"val_auroc {val_auroc:.4f} ({n_val_classes} cls)  lr {lr_used:.2e}  "
              f"train {t_train:.1f} s  val {t_val:.1f} s{'  *' if improved else ''}", flush=True)

    log = dict(config=cfg, cfg_hash=cfg_hash(cfg), seed=seed, classes=classes, n_train=len(tr),
               n_select=len(sel), n_params=n_params(model), steps_per_epoch=len(dl), workers=workers,
               best_epoch=best_epoch, best_val_macro_auroc=best, val_curve=curve,
               peak_gpu_mem_allocated_gb=(torch.cuda.max_memory_allocated() / 2**30) if amp else None,
               peak_gpu_mem_reserved_gb=(torch.cuda.max_memory_reserved() / 2**30) if amp else None,
               t_data_s=round(t_data, 2), train_wall_s=round(time.time() - t_start, 2), run_info=run_info())
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    return log


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = config_from_args(a)
    print("[config]", json.dumps(cfg), "seed", a.seed, "hash", cfg_hash(cfg), flush=True)
    train(cfg, a.seed, a.data, a.out, a.workers)


if __name__ == "__main__":
    main()
