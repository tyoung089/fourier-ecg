"""Random smooth spectral families (--aug rand): a fresh draw per sample per step.

The draws and the operator are the ecgfp.spectral toolbox, not re-implemented here:
    curves = ecgfp.spectral.families.sample(family, B, basis, generator, eps=..., eps_db=...)
    x'     = ecgfp.spectral.fourier.perturb(x, log_mag, phase, mode="shared", remove_shift=True)
i.e. lead-shared H = exp(a + i delta) on the 2-s reflect-padded record (N = 7000, H = 1 at DC and Nyquist),
best delay tau* removed. The draws come from a CPU float64 torch.Generator (device independent), then cast.

One scalar knob ("level") per family:
  phase      eps (rad):  max_f |delta| = eps        (smooth log-B-spline phase, K = 16, 0.67-150 Hz)
  magnitude  eps_db (dB): max_f |a| = eps_db       (smooth zero-phase gain)
  both       s: eps = s * eps_ref, eps_db = s * db_ref, with (eps_ref, db_ref) = the phase and magnitude
             levels at a median aligned RMS of 10% (calibrate_levels.py), so s = 1 combines two
             perturbations that are each "10%" and the phase:magnitude ratio is fixed
  minphase   eps_db (dB): a as in magnitude, delta = -Hilbert{a} (minimum phase, causal kernel)
  perbin     eps (rad):   delta_k iid U(-eps, eps) on every band bin (non-smooth; PhaseAT-like /
             phase-randomised surrogate)
DC: every family leaves the DC bin untouched (H(0) = 1), see base.py for why this makes the standardised
and the uV versions identical.
"""
import torch

from ecgfp.spectral.basis import default_basis
from ecgfp.spectral.families import FAMILIES, sample
from ecgfp.spectral.fourier import PAD, fft_length, perturb

UNITS = {"phase": "rad", "magnitude": "dB", "both": "s (x (eps_ref rad, db_ref dB))", "minphase": "dB",
         "perbin": "rad"}


def family_budgets(family, level, both_ref=None):
    """-> dict(eps=..., eps_db=...) for families.sample from the family's scalar level."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    level = float(level)
    if level < 0:
        raise ValueError("level must be >= 0")
    if family in ("phase", "perbin"):
        return dict(eps=level, eps_db=None)
    if family in ("magnitude", "minphase"):
        return dict(eps=None, eps_db=level)
    if both_ref is None or len(both_ref) != 2:
        raise ValueError("family 'both' needs both_ref = (eps_ref rad, db_ref dB)")
    return dict(eps=level * float(both_ref[0]), eps_db=level * float(both_ref[1]))


def draw(family, batch, level, generator, both_ref=None, n_samples=5000, pad=PAD, dtype=torch.float32,
         device="cpu"):
    """One independent lead-shared draw per sample: dict(log_mag, phase) (B, F) or None entries."""
    b = family_budgets(family, level, both_ref)
    basis = default_basis(fft_length(n_samples, pad))
    d = sample(family, batch, basis, generator, eps=b["eps"], eps_db=b["eps_db"], dtype=dtype, device=device)
    return dict(log_mag=d["log_mag"], phase=d["phase"])


def apply(x, curves, pad=PAD, return_info=False):
    """x' = fourier.perturb(x, ..., mode='shared', remove_shift=True)."""
    return perturb(x, log_mag=curves["log_mag"], phase=curves["phase"], mode="shared", remove_shift=True,
                   pad=pad, return_info=return_info)


class RandomSpectral:
    """Callable method object: x' = random family draw applied to x (no model involved)."""
    adversarial = False

    def __init__(self, family, level, both_ref=None, seed=0, tag=0):
        from .base import cpu_generator
        self.family, self.level, self.both_ref = family, float(level), both_ref
        family_budgets(family, level, both_ref)  # validate now
        self.gen = cpu_generator(seed, 101, tag)

    def __call__(self, model, x, y, strength=1.0):
        curves = draw(self.family, x.shape[0], self.level * strength, self.gen, self.both_ref, x.shape[-1],
                      dtype=torch.float32, device=x.device)
        with torch.no_grad():
            return apply(x.float(), curves)
