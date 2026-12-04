"""12-lead algebra for spectral perturbations.

Canonical order (same as ecgfp.data.readers.CANONICAL_LEADS): I, II, III, aVR, aVL, aVF, V1-V6.
Only 8 leads are independent (I, II, V1-V6). The other four are fixed by Einthoven and Goldberger:

    III = II - I,  aVR = -(I + II) / 2,  aVL = I - II / 2,  aVF = II - I / 2.

A linear filter applied identically to all 12 leads commutes with these combinations, so the
lead-shared mode preserves them exactly. Per-lead modes of ecgfp.spectral.fourier.perturb:
- "independent8": filter only I, II, V1-V6 (each with its own H), then recompute III, aVR, aVL, aVF
  from the filtered I and II. The output satisfies the algebra exactly. (Stored records carry
  small integer-uV rounding residuals in the derived leads; this mode replaces them by exact values.)
- "independent12": filter all 12 leads with their own H. This breaks the algebra and is ONLY a
  negative control (it produces an ECG no electrocardiograph can record).
"""
import torch

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
INDEPENDENT = (0, 1, 6, 7, 8, 9, 10, 11)   # I, II, V1-V6
DERIVED = (2, 3, 4, 5)                     # III, aVR, aVL, aVF
LEAD_MODES = ("shared", "independent8", "independent12")


def derived_from_I_II(lead_i, lead_ii):
    """(III, aVR, aVL, aVF) from leads I and II, each with the shape of lead I."""
    return lead_ii - lead_i, -(lead_i + lead_ii) / 2, lead_i - lead_ii / 2, lead_ii - lead_i / 2


def derive_limb_leads(x):
    """x (..., 12, T) -> copy with III, aVR, aVL, aVF recomputed from I and II (differentiable)."""
    if x.shape[-2] != 12:
        raise ValueError(f"expected 12 leads on dim -2, got {x.shape[-2]}")
    lead_i, lead_ii = x[..., 0, :], x[..., 1, :]
    return torch.stack([lead_i, lead_ii, *derived_from_I_II(lead_i, lead_ii),
                        *x[..., 6:, :].unbind(-2)], dim=-2)


def from_independent(x8):
    """x8 (..., 8, T) in the order I, II, V1-V6 -> the full 12-lead tensor (..., 12, T)."""
    if x8.shape[-2] != 8:
        raise ValueError(f"expected the 8 independent leads on dim -2, got {x8.shape[-2]}")
    lead_i, lead_ii = x8[..., 0, :], x8[..., 1, :]
    return torch.stack([lead_i, lead_ii, *derived_from_I_II(lead_i, lead_ii),
                        *x8[..., 2:, :].unbind(-2)], dim=-2)


def limb_residuals(x):
    """Residuals of the four lead relations, (..., 4, T): stored minus derived for III, aVR, aVL, aVF."""
    return x[..., 2:6, :] - derive_limb_leads(x)[..., 2:6, :]
