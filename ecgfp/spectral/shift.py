"""Remove the best overall time shift from a phase curve.

A linear phase -2*pi*f*tau is a pure delay by tau (x(t) -> x(t - tau)): harmless for diagnosis and
a waste of perturbation budget. Every perturbation therefore has its best-fitting delay removed.

Weighted least-squares fit of a linear phase
--------------------------------------------
Fit delta(f) ~ -2*pi*f*tau over the band bins (f_lo <= f <= f_hi), weighting each bin by
W(f) = sum_l |X_l(f)|^2, the power of the CLEAN, padded signal summed over leads:

    tau* = argmin_tau  sum_f W(f) (delta(f) + 2*pi*f*tau)^2
         = - sum_f W(f) f delta(f) / (2*pi * sum_f W(f) f^2).

Why these weights: the squared distortion of the padded record after a further delay by -tau is
sum_l sum_f |X_l(f)|^2 |exp(i(delta(f) + 2*pi*f*tau)) - 1|^2 (Parseval), and |exp(i*phi) - 1|^2 =
phi^2 + O(phi^4). So tau* is the time shift that minimises the small-angle approximation of the
RMS distortion; bins where the ECG has no energy do not pull the fit. W is data (no gradient);
tau* is linear in delta and hence in the spline coefficients theta.

Per-lead phases (..., L, F) with per-lead weights W_l(f) = |X_l(f)|^2 give ONE shift per record,
    tau* = - sum_l sum_f W_l f delta_l / (2*pi * sum_l sum_f W_l f^2),
which reduces to the formula above when all delta_l are equal (a common delay keeps the inter-lead
timing; a per-lead delay would itself be an inter-lead distortion).

Removal
-------
    delta~(f) = delta(f) + 2*pi*f*tau*   on all bins 0 < f < f_Nyquist,
i.e. the output is additionally delayed by -tau*. It is applied on ALL interior bins, not only the
band: a delay that stopped at f_lo or f_hi would be a phase jump there. The DC bin is untouched
(2*pi*0*tau = 0). The Nyquist bin (250 Hz) must stay H = 1 because it holds a single real
coefficient whose phase can only be 0 or pi (exp(-i*pi*fs*tau) is not real for a fractional delay).
Leaving it at 1 is harmless: the stored ECGs have negligible energy at 250 Hz (PTB-XL was recorded
at 400 Hz and holds no content above 200 Hz).
"""
import math

import torch


def _sum_dims(t):
    """All dims but the batch dim 0."""
    return tuple(range(1, t.dim()))


def best_shift(phase, weight, freqs, band):
    """tau* in seconds, shape (B,): W-weighted least-squares delay of `phase` over the band bins.

    phase  : (B, F) lead-shared or (B, L, F) per lead, radians
    weight : W with the same shape as phase (clean padded power; summed over leads for (B, F))
    freqs  : (F,) Hz,  band : (F,) bool
    """
    if weight.shape != phase.shape:
        raise ValueError(f"weight {tuple(weight.shape)} must match phase {tuple(phase.shape)}")
    f = torch.where(band, freqs, torch.zeros_like(freqs)).to(phase.dtype)
    num = (weight * f * phase).sum(dim=_sum_dims(phase))
    den = (weight * f * f).sum(dim=_sum_dims(phase))
    # an all-zero record has num = den = 0: any delay is optimal, return 0 instead of nan
    return -num / (2 * math.pi * den.clamp_min(torch.finfo(den.dtype).tiny))


def add_linear_phase(phase, tau, freqs):
    """phase + 2*pi*f*tau on the interior bins 0 < f < f_Nyquist (a delay by -tau); DC and Nyquist untouched.

    tau: (B,) seconds. Bin F-1 is the Nyquist bin (even FFT length).
    """
    lin = 2 * math.pi * freqs.to(phase.dtype)
    lin = torch.cat([lin[:-1], lin.new_zeros(1)])      # Nyquist bin stays 0 (lin[0] = 0 already)
    tau = tau.reshape(tau.shape + (1,) * (phase.dim() - 1))
    return phase + lin * tau


def remove_best_shift(phase, weight, freqs, band):
    """(delta~, tau*): the phase with its W-weighted best delay removed, and that delay (s, (B,))."""
    tau = best_shift(phase, weight, freqs, band)
    return add_linear_phase(phase, tau, freqs), tau
