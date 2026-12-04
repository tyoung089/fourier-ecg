"""The spectral perturbation operator: x -> crop(irfft(H * rfft(reflect_pad(x)))).

x is (B, L, T): L = 12 leads, T = 5000 samples at 500 Hz. The operator is linear in x, so units
do not matter (uV, mV or standardized all work).

Steps
-----
1. Reflect-pad P = 1000 samples (2 s) on both sides: N = T + 2P = 7000 (numpy/torch "reflect",
   the edge sample is not repeated). The FFT treats its input as periodic; the pad keeps the
   filter's impulse response from wrapping one end of the record onto the other.
2. rfft along time: F = N // 2 + 1 = 3501 bins, f_k = k * fs / N (spacing 0.0714 Hz).
   N must be even, so bin F - 1 is the Nyquist bin (250 Hz).
3. Multiply by H(f) = exp(a(f) + i*delta(f)): a = natural log of the gain (nepers), delta = phase (rad).
   H is (B, F) and shared by all leads (default), or (B, L, F) per lead.
4. irfft(n=N), then crop the central T samples.

DC and Nyquist bins: transfer_function() forces a = delta = 0 there, so H = 1 (real). The rfft
coefficients at DC and Nyquist of a real signal are real; multiplying them by a non-real H and
calling irfft would silently drop the imaginary part (irfft treats them as real). With H = 1 the
inverse is exact and the output is real by construction. Spline curves are 0 there anyway.

Everything is plain torch (autograd w.r.t. a and delta, CUDA). Runtime dtype float32 (complex64);
tests use float64. Half-precision inputs are computed in float32 with autocast disabled.
"""
import torch
import torch.nn.functional as F

from . import leads as leads_mod
from .basis import F_HI, F_LO, FS
from .shift import remove_best_shift

PAD = 1000  # samples = 2 s at 500 Hz


def fft_length(n_samples, pad=PAD):
    """N = T + 2 P. Must be even (so that the last rfft bin is the Nyquist bin)."""
    n = n_samples + 2 * pad
    if n % 2:
        raise ValueError(f"T + 2 * pad = {n} must be even")
    return n


def freq_grid(n_fft, fs=FS, dtype=torch.float64, device="cpu"):
    """(F,) rfft bin frequencies in Hz."""
    return torch.arange(n_fft // 2 + 1, dtype=dtype, device=device) * (fs / n_fft)


def band_mask(freqs, f_lo=F_LO, f_hi=F_HI):
    """(F,) bool: the band bins f_lo <= f <= f_hi."""
    return (freqs >= f_lo) & (freqs <= f_hi)


def _working_dtype(x):
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype


def pad_reflect(x, pad=PAD):
    """(B, L, T) -> (B, L, T + 2 pad), mirror without repeating the edge sample."""
    if not 0 < pad < x.shape[-1]:
        raise ValueError(f"need 0 < pad < T, got pad={pad}, T={x.shape[-1]}")
    return F.pad(x, (pad, pad), mode="reflect")


def padded_spectrum(x, pad=PAD):
    """rfft of the reflect-padded signal, (B, L, F) complex."""
    return torch.fft.rfft(pad_reflect(x.to(_working_dtype(x)), pad), dim=-1)


def spectral_weight(x, pad=PAD, per_lead=False):
    """W(f) = sum_l |X_l(f)|^2 of the clean padded signal, (B, F); per_lead=True keeps (B, L, F). No grad."""
    with torch.no_grad():
        X = padded_spectrum(x.detach(), pad)
        p = X.real ** 2 + X.imag ** 2
    return p if per_lead else p.sum(dim=-2)


def interior_mask(n_freqs, dtype=torch.float64, device="cpu"):
    """(F,) 1 on bins 0 < k < F - 1, 0 on the DC and Nyquist bins."""
    m = torch.ones(n_freqs, dtype=dtype, device=device)
    m[0] = m[-1] = 0
    return m


def transfer_function(log_mag=None, phase=None):
    """H = exp((a + i delta) * m) with m = 0 on DC and Nyquist, so H = 1 (exactly real) there.

    log_mag a and phase delta: real, same shape (..., F); either may be None (= 0).
    """
    ref = log_mag if log_mag is not None else phase
    if ref is None:
        raise ValueError("give log_mag and/or phase")
    if log_mag is not None and phase is not None and log_mag.shape != phase.shape:
        raise ValueError(f"log_mag {tuple(log_mag.shape)} and phase {tuple(phase.shape)} differ")
    a = log_mag if log_mag is not None else torch.zeros_like(ref)
    d = phase if phase is not None else torch.zeros_like(ref)
    dtype = torch.promote_types(a.dtype, d.dtype)
    a, d = a.to(dtype), d.to(dtype)
    m = interior_mask(ref.shape[-1], dtype, ref.device)
    return torch.exp(torch.complex(a * m, d * m))


def apply_transfer(x, H, pad=PAD, crop=True, X=None):
    """crop(irfft(H * rfft(pad(x)))). x (B, L, T); H (B, F) lead-shared or (B, L, F) per lead.

    crop=False returns the full padded output (B, L, N). X: optional precomputed padded_spectrum(x).
    H should come from transfer_function() (H = 1 at DC and Nyquist).
    """
    T = x.shape[-1]
    n = fft_length(T, pad)
    if X is None:
        X = padded_spectrum(x, pad)
    if H.shape[-1] != X.shape[-1]:
        raise ValueError(f"H has {H.shape[-1]} bins, the padded signal has {X.shape[-1]}")
    if H.dim() == 2:
        H = H[:, None, :]
    elif H.dim() != 3 or H.shape[1] != X.shape[1]:
        raise ValueError(f"H must be (B, F) or (B, L, F) with L = {X.shape[1]}, got {tuple(H.shape)}")
    y = torch.fft.irfft(X * H.to(X.dtype), n=n, dim=-1)
    return y[..., pad:pad + T] if crop else y


def perturb(x, log_mag=None, phase=None, *, mode="shared", remove_shift=True, pad=PAD, fs=FS,
            band=(F_LO, F_HI), return_info=False):
    """Apply the filter exp(a + i delta) to a batch of ECGs, optionally removing the best time shift.

    x       : (B, 12, T) real.
    log_mag : a (nepers), phase : delta (rad), each (B, F) for mode="shared", or (B, 8, F) for
              "independent8" (leads I, II, V1-V6; III, aVR, aVL, aVF are then derived), or
              (B, 12, F) for "independent12" (negative control only). Either may be None.
    remove_shift : replace delta by delta + 2 pi f tau* on 0 < f < Nyquist, with tau* the W-weighted
              least-squares delay of delta over the band bins (ecgfp.spectral.shift).
    Returns y (B, 12, T), or (y, info) with info = dict(H, tau [s, (B,)] or None, phase [delta used]).
    """
    if mode not in leads_mod.LEAD_MODES:
        raise ValueError(f"mode must be one of {leads_mod.LEAD_MODES}")
    if x.dim() != 3 or x.shape[1] != 12:
        raise ValueError(f"x must be (B, 12, T), got {tuple(x.shape)}")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.to(_working_dtype(x))
        xs = x[:, list(leads_mod.INDEPENDENT)] if mode == "independent8" else x
        n_curve_leads = {"shared": None, "independent8": 8, "independent12": 12}[mode]
        for c in (log_mag, phase):
            if c is None:
                continue
            want = (x.shape[0], c.shape[-1]) if n_curve_leads is None else (x.shape[0], n_curve_leads, c.shape[-1])
            if tuple(c.shape) != want:
                raise ValueError(f"mode={mode}: curves must have shape {want}, got {tuple(c.shape)}")

        X = padded_spectrum(xs, pad)
        freqs = freq_grid(fft_length(x.shape[-1], pad), fs, x.dtype, x.device)
        if log_mag is None and phase is None:
            log_mag = torch.zeros(x.shape[0], *(() if n_curve_leads is None else (n_curve_leads,)),
                                  len(freqs), dtype=x.dtype, device=x.device)
        tau = None
        if remove_shift and phase is not None:
            with torch.no_grad():
                w = X.real ** 2 + X.imag ** 2
                w = w.sum(dim=-2) if mode == "shared" else w
            phase, tau = remove_best_shift(phase, w.to(phase.dtype), freqs.to(phase.dtype),
                                           band_mask(freqs, *band))
        H = transfer_function(log_mag, phase)
        y = apply_transfer(xs, H, pad, X=X)
        if mode == "independent8":
            y = leads_mod.from_independent(y)
    if return_info:
        return y, dict(H=H, tau=tau, phase=phase)
    return y
