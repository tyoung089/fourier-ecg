"""The methods behind `python -m ecgfp.train --aug ...`: config dict, method objects, the training step.

    --aug none                      ERM, unchanged code path and config (no "aug" key)
    --aug std                       standard ECG augmentation (standard_aug.py)
    --aug rand --family F [--level L] [--both-ref EPS,DB]   random spectral family (random_aug.py); default level
                                    phase 0.226452, magnitude 1.80879, both 0.697587 with --both-ref 0.226452,1.80879
    --aug pgd     [--level 3.33]    time-domain L-inf PGD, eps in uV (pgd_time.py)
    --aug phaseat [--level 0.2618]  PhaseAT-1D, eps in rad (phaseat1d.py)
    --aug wavelet [--level 1]       adversarial analytic-band local-phase ("wavelet") twin, a scale s on the design
                                    budget (bands < 3 Hz 45 deg, 3-8 Hz 2 ms, >= 8 Hz 1 ms of local shift; wavelet.py)
    --aug wavelet-rand [--level 1]  control: the wavelet twin at a RANDOM corner of its box (theta = +-s eps_b, no
                                    attack), with the wavelet twin's warm-up and ramp (wavelet_controls.py)
    --aug wavelet-mag [--level 0.669]   control: adversarial wavelet band-envelope GAIN, x' = x + sum_b Re{z_b} g_b,
                                    |g_b| <= min(s eps_b, 0.9) on the wavelet twin's knots (wavelet_controls.py)
    --aug wavelet-mag-rand [--level 0.669]   wavelet-mag's twin at a RANDOM corner of its box (theta = +-min(s eps_b,
                                    0.9), no attack), with the wavelet twin's warm-up and ramp (wavelet_controls.py)
    --aug wavelet-both [--level 0.395]  adversarial phase AND gain per band, x' = x + sum_b Re{z_b ((1 + g_b)
                                    e^(i phi_b) - 1)}, |phi_b| <= c eps_b, |g_b| <= min(c 0.669 eps_b, 0.9), both knot sets
                                    attacked together (wavelet_controls.py)
    --aug wavelet-both-rand [--level 0.395]  wavelet-both's twin at a RANDOM corner of its two boxes (no attack),
                                    with the wavelet twin's warm-up and ramp (wavelet_controls.py)
    attacks also: --attack-steps 5 --warmup-epochs 5 --ramp-epochs 5
    wavelet-rand, wavelet-mag-rand, wavelet-both-rand also: --warmup-epochs 5 --ramp-epochs 5 (no attack steps)
    Every default level above is the strength of the report's setting (DEFAULT_LEVEL, RAND_LEVEL, RAND_BOTH_REF).

Objective for every method: LAMBDA BCE(model(x), y) + (1 - LAMBDA) BCE(model(x'), y), LAMBDA = 0.5, with two
forward passes in training mode (x and x' get their own BatchNorm batch statistics, as in the PhaseAT
reference). Order per step: forward x, backward LAMBDA * L(x) (frees its graph before the attack), build x'
(attacks: eval mode, frozen parameters), forward x', backward (1 - LAMBDA) * L(x'), one optimizer step.
Attacks during warm-up (strength 0): no adversarial term, the step is the ERM step.
SCHEDULED methods (the attacks and wavelet-rand) have a budget that follows warm-up + ramp (strength); every other method
always runs at strength 1. wavelet-rand is not an attack (method.adversarial False: no model call, no attack steps) but
carries method.scheduled = True, so train_step takes the ERM step at strength 0 for it too: it shares the wavelet twin's
schedule exactly and differs from it only in how theta is chosen. Its config has warmup_epochs and ramp_epochs (and no
steps / step_frac / attack_mode); --attack-steps is refused for it. wavelet-mag-rand and wavelet-both-rand (RANDOM_DRAWS,
with wavelet-rand) are scheduled and configured exactly as wavelet-rand; wavelet-both is an attack (ATTACKS).
"""
import torch

from ecgfp.spectral.families import FAMILIES

from . import pgd_time, phaseat1d, standard_aug, wavelet, wavelet_controls
from .base import LAMBDA, LOSS_SCALE, Norm, aligned_rms_uv, eval_losses, ramp
from .random_aug import UNITS, RandomSpectral, family_budgets

METHODS = ("none", "std", "rand", "pgd", "phaseat", "wavelet", "wavelet-rand", "wavelet-mag", "wavelet-mag-rand",
           "wavelet-both", "wavelet-both-rand")
AUG_CHOICES = METHODS   # ecgfp.train --aug
NO_LEVEL = ("std",)    # methods without a --level
ATTACKS = ("pgd", "phaseat", "wavelet", "wavelet-mag", "wavelet-both")
RANDOM_DRAWS = ("wavelet-rand", "wavelet-mag-rand", "wavelet-both-rand")   # scheduled, drawn (no attack, no attack keys)
SCHEDULED = ATTACKS + RANDOM_DRAWS    # budget x warm-up + ramp (strength); at strength 0 the step is the ERM step
# default --level of each method = the strength of the report's setting (pgd_time.EPS_UV = 25 uV stays the module
# default of the PGD class)
DEFAULT_LEVEL = {"pgd": 3.33, "phaseat": phaseat1d.EPS_RAD, "wavelet": wavelet.SCALE,
                 "wavelet-rand": wavelet.SCALE, "wavelet-mag": 0.669, "wavelet-mag-rand": 0.669,
                 "wavelet-both": 0.395, "wavelet-both-rand": 0.395}
# --aug rand: default --level per family and default --both-ref, the report's levels (each setting changes a record by
# 10% median aligned RMS)
RAND_LEVEL = {"phase": 0.226452, "magnitude": 1.80879, "both": 0.697587}
RAND_BOTH_REF = (0.226452, 1.80879)
# LEVEL_UNIT and MODULE_CONFIG are recorded in each run's configuration and hashed (cfg_hash), so their text is kept
# exactly as the runs were trained with (R3 = --aug wavelet --level 1)
LEVEL_UNIT = {"pgd": "uV (L-inf eps)", "phaseat": "rad (|delta| <= eps)",
              "wavelet": "scale s on the per-band budget (|phi_b| <= s eps_b; s = 1: bands < 3 Hz 45 deg, 3-8 Hz 2 ms, "
                         ">= 8 Hz 1 ms of local shift at the band centre)",
              "wavelet-rand": "scale s on the wavelet per-band budget (theta_bk = +-s eps_b, a random box corner; s = 1: "
                              "the box of --aug wavelet --level 1)",
              "wavelet-mag": "scale s on the per-band gain bound (|g_b| <= min(s eps_b, 0.9); eps_b the wavelet twin's "
                             "per-band bound)",
              "wavelet-mag-rand": "scale s on the per-band gain bound (theta_bk = +-min(s eps_b, 0.9), a random box corner; "
                                  "the box of --aug wavelet-mag --level s)",
              "wavelet-both": f"common multiple c on both boxes (|phi_b| <= c eps_b, |g_b| <= min(c "
                              f"{wavelet_controls.MAG_RATIO:g} eps_b, 0.9); c = 1: R3's phase box and wavelet-mag's "
                              f"gain box at its level {wavelet_controls.MAG_RATIO:g})",
              "wavelet-both-rand": "common multiple c on both boxes of --aug wavelet-both (phase and gain knots at a random "
                                   "corner, independent signs)"}
STEP_FRAC = {"pgd": pgd_time.STEP_FRAC, "phaseat": phaseat1d.STEP_FRAC, "wavelet": wavelet.STEP_FRAC,
             "wavelet-mag": wavelet.STEP_FRAC, "wavelet-both": wavelet.STEP_FRAC}  # eta = frac eps / K
DEFAULT_STEPS, DEFAULT_WARMUP, DEFAULT_RAMP = 5, 5, 5
MODULE_CONFIG = {"std": standard_aug.CONFIG, "pgd": pgd_time.CONFIG, "phaseat": phaseat1d.CONFIG,
                 "wavelet": wavelet.CONFIG, "wavelet-rand": wavelet_controls.CONFIG_RAND,
                 "wavelet-mag": wavelet_controls.CONFIG_MAG, "wavelet-mag-rand": wavelet_controls.CONFIG_MAG_RAND,
                 "wavelet-both": wavelet_controls.CONFIG_BOTH, "wavelet-both-rand": wavelet_controls.CONFIG_BOTH_RAND}


def parse_both_ref(s):
    if s is None:
        return None
    v = [float(t) for t in str(s).split(",")]
    if len(v) != 2 or min(v) <= 0:
        raise SystemExit("--both-ref must be 'eps_ref_rad,db_ref_dB' (two positive numbers)")
    return v


def aug_config(aug, family=None, level=None, both_ref=None, steps=DEFAULT_STEPS, warmup_epochs=DEFAULT_WARMUP,
               ramp_epochs=DEFAULT_RAMP):
    """The config entry of a method (None for --aug none). Every hyperparameter is recorded, so it is hashed."""
    if aug not in METHODS:
        raise SystemExit(f"--aug must be one of {AUG_CHOICES}")
    both_ref = parse_both_ref(both_ref) if isinstance(both_ref, str) else both_ref
    attack_opts = (steps, warmup_epochs, ramp_epochs) != (DEFAULT_STEPS, DEFAULT_WARMUP, DEFAULT_RAMP)
    if aug in SCHEDULED and aug not in ATTACKS and steps != DEFAULT_STEPS:
        raise SystemExit(f"--attack-steps only with --aug {'|'.join(ATTACKS)} (--aug {aug} draws its twin: no attack)")
    if aug == "none":
        if family is not None or level is not None or both_ref is not None or attack_opts:
            raise SystemExit("--family/--level/--both-ref/--attack-steps/--warmup-epochs/--ramp-epochs need --aug")
        return None
    if aug != "rand" and (family is not None or both_ref is not None):
        raise SystemExit("--family/--both-ref only with --aug rand")
    if aug not in SCHEDULED and attack_opts:
        raise SystemExit(f"--attack-steps/--warmup-epochs/--ramp-epochs only with --aug {'|'.join(SCHEDULED)}")
    cfg = dict(method=aug, lam=LAMBDA)
    if aug == "rand":
        if family not in FAMILIES or (level is None and family not in RAND_LEVEL):
            raise SystemExit(f"--aug rand needs --family {FAMILIES} and --level (default only for {tuple(RAND_LEVEL)})")
        if level is None:
            level = RAND_LEVEL[family]
        if family == "both" and both_ref is None:
            both_ref = list(RAND_BOTH_REF)
        if (family == "both") != (both_ref is not None):
            raise SystemExit("--both-ref is only allowed for --family both")
        family_budgets(family, level, both_ref)
        cfg.update(family=family, level=float(level), unit=UNITS[family], both_ref=both_ref, lead_mode="shared",
                   remove_shift=True, pad_samples=1000)
    elif aug in NO_LEVEL:       # std
        if level is not None:
            raise SystemExit(f"--level is not used by --aug {aug}")
        cfg.update(MODULE_CONFIG[aug])
    elif aug in RANDOM_DRAWS:   # scheduled like the attacks, no attack keys (steps, step_frac, attack_mode, loss scale)
        if warmup_epochs < 0 or ramp_epochs < 0:
            raise SystemExit("need --warmup-epochs >= 0, --ramp-epochs >= 0")
        lvl = DEFAULT_LEVEL[aug] if level is None else float(level)
        if lvl <= 0:
            raise SystemExit("--level must be > 0")
        cfg.update(level=lvl, unit=LEVEL_UNIT[aug], warmup_epochs=warmup_epochs, ramp_epochs=ramp_epochs)
        cfg.update(MODULE_CONFIG[aug])
    else:
        if steps < 1 or warmup_epochs < 0 or ramp_epochs < 0:
            raise SystemExit("need --attack-steps >= 1, --warmup-epochs >= 0, --ramp-epochs >= 0")
        lvl = DEFAULT_LEVEL[aug] if level is None else float(level)
        if lvl <= 0:
            raise SystemExit("--level must be > 0")
        cfg.update(level=lvl, unit=LEVEL_UNIT[aug], steps=steps, step_frac=STEP_FRAC[aug], warmup_epochs=warmup_epochs,
                   ramp_epochs=ramp_epochs, attack_mode="eval, frozen parameters", amp_loss_scale=LOSS_SCALE)
        cfg.update(MODULE_CONFIG[aug])
    return cfg


def _method(cfg, norm, seed, device, amp, tag):
    m = cfg["method"]
    if m == "rand":
        return RandomSpectral(cfg["family"], cfg["level"], cfg.get("both_ref"), seed=seed, tag=tag)
    if m == "std":
        return standard_aug.StandardAug(norm, seed=seed, device=device, tag=tag)
    if m == "pgd":
        return pgd_time.PGD(norm, cfg["level"], cfg["steps"], cfg["step_frac"], amp=amp, seed=seed, device=device,
                            tag=tag)
    if m == "phaseat":
        return phaseat1d.PhaseAT1D(cfg["level"], cfg["steps"], cfg["step_frac"], amp=amp)
    if m == "wavelet":
        return wavelet.Wavelet(cfg["level"], cfg["steps"], cfg["step_frac"], amp=amp)
    if m == "wavelet-rand":
        return wavelet_controls.WaveletRand(cfg["level"], seed=seed, tag=tag)
    if m == "wavelet-mag":
        return wavelet_controls.WaveletMag(cfg["level"], cfg["steps"], cfg["step_frac"], amp=amp)
    if m == "wavelet-mag-rand":
        return wavelet_controls.WaveletMagRand(cfg["level"], seed=seed, tag=tag)
    if m == "wavelet-both":
        return wavelet_controls.WaveletBoth(cfg["level"], cfg["steps"], cfg["step_frac"], amp=amp)
    if m == "wavelet-both-rand":
        return wavelet_controls.WaveletBothRand(cfg["level"], seed=seed, tag=tag)
    raise ValueError(m)


def build(cfg, norm, seed, device, amp, tag=0):
    """Method object for a config entry. tag separates independent random streams (training 0)."""
    method = _method(cfg, norm, seed, device, amp, tag)
    return method


def strength(cfg, epoch):
    """Budget multiplier of 1-based epoch: SCHEDULED methods (attacks, RANDOM_DRAWS) follow warm-up + ramp, other methods
    are always 1."""
    if cfg["method"] in SCHEDULED:
        return ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"])
    return 1.0


class EpochStats:
    """Per-epoch sums on the device (no GPU sync per step) and the first-batch diagnostics."""

    def __init__(self, device):
        self.sum_clean = torch.zeros((), device=device)
        self.sum_aug = torch.zeros((), device=device)
        self.n, self.n_aug, self.first = 0, 0, None

    def row(self, method):
        out = dict(train_loss_clean=float(self.sum_clean) / max(self.n, 1),
                   train_loss_aug=(float(self.sum_aug) / self.n_aug) if self.n_aug else None)
        out.update(self.first or {})
        if hasattr(method, "n_fallback"):  # attack steps so far (cumulative over epochs)
            out["n_fp32_fallback_total"] = int(method.n_fallback)
            out["n_nonfinite_total"] = int(method.n_nonfinite)
        return out


@torch.no_grad()
def first_batch_diagnostics(model, x, x2, y, amp, norm):
    """Aligned relative RMS of x' vs x (uV, per-lead mean of x removed) and the eval-mode loss increase (all
    classes)."""
    r = aligned_rms_uv(x, x2, norm).cpu()
    lc, la = eval_losses(model, x, y, amp), eval_losses(model, x2, y, amp)
    out = dict(fb_n=int(len(x)), fb_aligned_rms_median=float(r.median()), fb_aligned_rms_mean=float(r.mean()),
               fb_eval_loss_clean=float(lc.mean()), fb_eval_loss_aug=float(la.mean()),
               fb_eval_loss_increase=float((la - lc).mean()), fb_max_abs_change_std=float((x2 - x).abs().max()))
    return out


def train_step(model, method, x, y, loss_fn, opt, scaler, amp, s, stats, norm, lam=LAMBDA):
    """One optimizer-ready step of the objective (module docstring). Returns the objective (detached).
    The caller then runs scaler.step(opt), scaler.update(), sched.step()."""
    dev = x.device.type
    opt.zero_grad(set_to_none=True)
    with torch.autocast(dev, dtype=torch.float16, enabled=amp):
        logits = model(x)
    loss_c = loss_fn(logits.float(), y)
    stats.sum_clean += loss_c.detach() * len(x)
    stats.n += len(x)
    if (method.adversarial or getattr(method, "scheduled", False)) and s <= 0:     # warm-up: plain ERM step
        scaler.scale(loss_c).backward()
        return loss_c.detach()
    scaler.scale(lam * loss_c).backward()
    x2 = method(model, x, y, s)
    if stats.first is None:
        stats.first = dict(first_batch_diagnostics(model, x, x2, y, amp, norm), strength=s)
        if hasattr(method, "first_batch_extra"):    # the wavelet methods: share of knots on the box face, level
            stats.first.update(method.first_batch_extra())
    with torch.autocast(dev, dtype=torch.float16, enabled=amp):
        logits2 = model(x2)
    loss_a = loss_fn(logits2.float(), y)
    scaler.scale((1 - lam) * loss_a).backward()
    stats.sum_aug += loss_a.detach() * len(x)
    stats.n_aug += len(x)
    return (lam * loss_c + (1 - lam) * loss_a).detach()


def describe(cfg):
    """One line for logs."""
    if cfg is None:
        return "none (ERM)"
    m = cfg["method"]
    if m == "rand":
        extra = f" both_ref={cfg['both_ref']}" if cfg.get("both_ref") else ""
        return f"rand family={cfg['family']} level={cfg['level']:g} {cfg['unit']}{extra}"
    if m in SCHEDULED:
        k = f"K={cfg['steps']}" if m in ATTACKS else "random draw (no attack)"
        return (f"{m} level={cfg['level']:g} {cfg['unit']} {k} warmup={cfg['warmup_epochs']} "
                f"ramp={cfg['ramp_epochs']}")
    return m
