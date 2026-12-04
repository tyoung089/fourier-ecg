"""Group delay, dispersion, and the millisecond <-> radian bridge.

Group delay  tau_g(f) = -(1 / 2 pi) d delta / df   (seconds; how long the envelope of the
components near f is delayed). For a spline phase delta = sum_k theta_k B_k it is analytic:
tau_g = -(1 / 2 pi) sum_k theta_k dB_k/df, with dB/df from the chain rule in u = ln f (basis.py).

Mean delay tau_bar and dispersion
---------------------------------
Dispersion is tau_g(f) - tau_bar: only frequency-DEPENDENT delay changes a waveform's shape.
We take tau_bar = tau*, the W-weighted least-squares delay of ecgfp.spectral.shift. tau* is itself a
weighted mean of tau_g. With delta(f) = -2 pi int_0^f tau_g(u) du (delta = 0 below f_lo):

    tau* = - sum_k W_k f_k delta_k / (2 pi sum_k W_k f_k^2)          (k over band bins)
         = sum_k W_k f_k int_0^{f_k} tau_g(u) du / sum_k W_k f_k^2
         = int_0^inf omega(u) tau_g(u) du,   omega(u) = sum_{k: f_k >= u} W_k f_k / sum_k W_k f_k^2,

with omega >= 0 and int omega du = sum_k W_k f_k * f_k / sum_k W_k f_k^2 = 1 (an exact identity).
So the dispersion tau_g - tau* is
exactly the group delay of the shift-corrected phase delta~ = delta + 2 pi f tau*, and it is linear in theta.

Why it matters: if |tau_g(u) - tau_bar| <= dt for all u <= f, then
|delta~(f)| = |2 pi int_0^f (tau_g - tau_bar) du| <= 2 pi f dt: the group-delay bound implies the
time-equivalent phase bound |delta~(f)| <= 2 pi f dt (but not conversely).

Max dispersion is taken over the band bins f_lo <= f <= f_hi. Below f_lo a spline phase has
tau_g = 0, i.e. dispersion -tau*, which is small when tau* is (it is reported separately).
"""
import math

import numpy as np
import torch


def group_delay(coef, basis):
    """Analytic tau_g (s) of delta = coef @ B: (..., K) -> (..., F)."""
    return -basis.curve(coef, deriv=1) / (2 * math.pi)


def group_delay_numeric(phase, freqs):
    """tau_g (s) of any phase curve on a uniform grid by finite differences: (..., F) -> (..., F).

    Second-order central differences inside, first-order one-sided at the two ends (torch.gradient).
    Used for curves that are not splines (minimum phase) and to cross-check group_delay().
    """
    df = float(freqs[1] - freqs[0])
    return -torch.gradient(phase, spacing=df, dim=-1)[0] / (2 * math.pi)


def dispersion(tau_g, tau_bar):
    """tau_g - tau_bar (s). tau_g (B, F) or (B, L, F); tau_bar (B,)."""
    return tau_g - tau_bar.reshape(tau_bar.shape + (1,) * (tau_g.dim() - 1))


def max_dispersion_ms(tau_g, tau_bar, band):
    """max over band bins (and leads) of |tau_g - tau_bar|, in ms, shape (B,)."""
    d = dispersion(tau_g, tau_bar)[..., band].abs()
    return 1e3 * d.reshape(d.shape[0], -1).amax(dim=-1)


def mean_delay_weight(u, weight, freqs, band):
    """omega(u) of the identity tau* = int omega(u) tau_g(u) du, for one record (numpy, float64).

    u: frequencies (Hz) where omega is evaluated; weight W (F,) (summed over leads); freqs (F,); band (F,) bool.
    omega(u) = sum_{band k: f_k >= u} W_k f_k / sum_{band k} W_k f_k^2  (a decreasing step function).
    """
    w, f = np.asarray(weight, dtype=np.float64)[band], np.asarray(freqs, dtype=np.float64)[band]
    tail = np.cumsum((w * f)[::-1])[::-1]                    # tail[j] = sum_{i >= j} W_i f_i
    j = np.searchsorted(f, np.asarray(u, dtype=np.float64), side="left")  # first band bin with f_k >= u
    out = np.where(j < len(f), tail[np.minimum(j, len(f) - 1)], 0.0)
    return out / np.sum(w * f * f)


def phase_bound(freqs, dt):
    """Time-equivalent phase bound 2 pi f dt (rad): the phase that delays a sinusoid at f by dt seconds."""
    return 2 * math.pi * freqs * dt


def time_equivalent(eps, freqs):
    """The delay (s) that a phase eps (rad) means at frequency f: eps / (2 pi f)."""
    return eps / (2 * math.pi * freqs)
