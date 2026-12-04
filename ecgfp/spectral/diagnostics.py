"""Diagnostics of a transfer function H on the rfft grid, and of perturbed signals.

Impulse responses live on the N-point circle (N = 7000 = 14 s): h = irfft(H, n=N), centred with
fftshift so that index N // 2 is t = 0; t in [-7, 7) s. Lags beyond +-P (P = 2 s pad) are where the
circular convolution wraps one end of the padded record onto the cropped window.

By default the locality measures use the perturbation kernel, the impulse response of H - 1
(subtract_identity=True): the response of H itself is dominated by the identity spike at t = 0,
which would make every fraction tiny and uninformative.

Signal measures (per record, over all leads and samples):
  relative_rms         ||y - x|| / ||x||
  aligned_relative_rms min_tau ||y(. + tau) - x|| / ||x||, y(. + tau) by band-limited
                       fractional shift (pad, linear phase, crop); tau is the delay of y relative to x,
                       searched on a grid then refined by golden section.
Both are uncentred: subtract each lead's mean first if DC offsets should not count in ||x||.
"""
import math

import numpy as np
import torch

from .basis import FS
from .fourier import PAD, fft_length, freq_grid, interior_mask, padded_spectrum
from .groupdelay import group_delay_numeric


def impulse_response(H, fs=FS, subtract_identity=False):
    """(t, h): centred impulse response(s) of H (..., F) on the N = 2 (F - 1) point circle.

    t (N,) seconds, t[N // 2] = 0; h (..., N) real. subtract_identity: response of H - 1.
    """
    n = 2 * (H.shape[-1] - 1)
    G = H - 1 if subtract_identity else H
    h = torch.fft.fftshift(torch.fft.irfft(G, n=n, dim=-1), dim=-1)
    t = (torch.arange(n, dtype=h.dtype, device=h.device) - n // 2) / fs
    return t, h


def energy_fraction_outside(h, t, t_half):
    """Fraction of sum h^2 at |t| > t_half, per curve: (..., N) -> (...)."""
    e = h ** 2
    return e[..., t.abs() > t_half].sum(-1) / e.sum(-1)


def locality(H, t_half, fs=FS):
    """Fraction of the perturbation kernel's (H - 1) energy at |t| > t_half."""
    t, h = impulse_response(H, fs, subtract_identity=True)
    return energy_fraction_outside(h, t, t_half)


def pad_leakage(H, pad=PAD, fs=FS):
    """Fraction of the perturbation kernel's (H - 1) energy beyond the reflect pad, |t| > pad / fs."""
    return locality(H, pad / fs, fs)


def negative_time_fraction(H, fs=FS, subtract_identity=True):
    """Fraction of the impulse-response energy at t < 0 (0 for a causal filter)."""
    t, h = impulse_response(H, fs, subtract_identity)
    e = h ** 2
    return e[..., t < 0].sum(-1) / e.sum(-1)


def relative_rms(x, y, margin=0):
    """||y - x|| / ||x|| per record over leads and samples [margin, T - margin): (B, L, T) -> (B,)."""
    win = slice(margin, x.shape[-1] - margin)
    x, y = x[..., win], y[..., win]
    return ((y - x) ** 2).sum(dim=(-2, -1)).sqrt() / (x ** 2).sum(dim=(-2, -1)).sqrt()


def _delayer(y, pad=PAD, fs=FS):
    """Return tau -> y(t - tau) for a fixed y (B, L, T): pad + rfft once, then one irfft per call.

    Band-limited fractional delay: multiply by exp(-2 pi i f tau) on 0 < f < Nyquist (the Nyquist bin
    is left unchanged, as in the operator), irfft, crop.
    """
    T = y.shape[-1]
    n = fft_length(T, pad)
    f = freq_grid(n, fs, y.dtype, y.device)
    Y = padded_spectrum(y, pad)
    lin = -2 * math.pi * f * interior_mask(len(f), y.dtype, y.device)

    def shifted(tau):
        rot = torch.polar(torch.ones_like(f), lin * tau.reshape(-1, 1, 1)).to(Y.dtype)
        return torch.fft.irfft(Y * rot, n=n, dim=-1)[..., pad:pad + T]
    return shifted


def delay(y, tau, pad=PAD, fs=FS):
    """y(t - tau) per record; y (B, L, T), tau (B,) seconds."""
    return _delayer(y, pad, fs)(tau)


@torch.no_grad()
def aligned_relative_rms(x, y, max_shift=0.02, grid_step=0.001, tol=1e-6, margin=None, pad=PAD, fs=FS):
    """(rms, tau): min over |tau| <= max_shift of ||y(t + tau) - x|| / ||x||, and the minimiser (s).

    tau is the delay of y relative to x: y = x(t - tau0) gives tau = tau0 and rms = 0.
    Both norms run over samples [margin, T - margin), margin = ceil(max_shift * fs) by default
    (10 samples = 20 ms): near the ends y(t + tau) needs samples outside the window, which only the
    reflect pad (a mirror with a slope kink) can supply.

    Grid search with step grid_step (s), then golden-section refinement in +-grid_step around the
    best grid point until the bracket is < tol (s). Vectorised over the batch; float64 recommended.
    """
    shifted = _delayer(y, pad, fs)
    if margin is None:
        margin = math.ceil(max_shift * fs)
    win = slice(margin, y.shape[-1] - margin)
    norm2 = (x[..., win] ** 2).sum(dim=(-2, -1))

    def err(tau):
        return ((shifted(-tau)[..., win] - x[..., win]) ** 2).sum(dim=(-2, -1))   # shifted(-tau) = y(t + tau)

    B = y.shape[0]
    m = int(round(max_shift / grid_step))
    grid = grid_step * torch.arange(-m, m + 1, dtype=y.dtype, device=y.device)   # contains tau = 0 exactly
    errs = torch.stack([err(g.expand(B)) for g in grid], dim=1)              # (B, G)
    e_best, i_best = errs.min(dim=1)
    best = grid[i_best]
    lo, hi = best - grid_step, best + grid_step
    g = (math.sqrt(5) - 1) / 2                                               # 1/golden ratio; g^2 = 1 - g
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    ec, ed = err(c), err(d)
    while float((hi - lo).max()) > tol:
        left = ec < ed                       # the minimum lies in [lo, d]; otherwise in [c, hi]
        hi, lo = torch.where(left, d, hi), torch.where(left, lo, c)
        # one new point per step: on the left the old c becomes the new d, on the right the old d the new c
        p = torch.where(left, hi - g * (hi - lo), lo + g * (hi - lo))
        ep = err(p)
        c, d, ec, ed = (torch.where(left, p, d), torch.where(left, c, p),
                        torch.where(left, ep, ed), torch.where(left, ec, ep))
    tau = (lo + hi) / 2
    e_tau = err(tau)
    # keep the best grid point if the refinement (tolerance tol) ended above it, so that the result is
    # never above the unaligned error (tau = 0 is a grid point)
    better = e_tau <= e_best
    return (torch.where(better, e_tau, e_best) / norm2).sqrt(), torch.where(better, tau, best)


def response_curves(H, freqs, fs=FS):
    """|H| (dB), unwrapped phase (rad) and numeric group delay (ms) of H (..., F), for plotting (numpy)."""
    H = H.detach()
    mag_db = 20 * torch.log10(H.abs())
    phase = torch.from_numpy(np.unwrap(torch.angle(H).cpu().numpy(), axis=-1)).to(H.real.dtype)
    gd_ms = 1e3 * group_delay_numeric(phase, torch.as_tensor(freqs, dtype=phase.dtype))
    return dict(freqs=np.asarray(freqs), mag_db=mag_db.cpu().numpy(), phase=phase.cpu().numpy(),
                group_delay_ms=gd_ms.cpu().numpy())
