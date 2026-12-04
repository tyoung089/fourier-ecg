"""Random spectral perturbation families (--aug rand).

Each sampler returns curves on the rfft grid (log_mag a in nepers, phase delta in rad) that go
straight into ecgfp.spectral.fourier.perturb(x, log_mag=..., phase=...). Shapes: (B, F) for the
lead-shared mode, (B, n_leads, F) for the per-lead modes (n_leads = 8 or 12).

  "phase"     smooth phase only: theta ~ U(-1, 1)^K, delta = theta @ B, rescaled so max_f |delta| = eps rad
  "magnitude" smooth magnitude only: phi ~ U(-1, 1)^K, a = phi @ B, rescaled so max_f |a| = eps_db (in dB)
  "both"      independent theta and phi, each rescaled to its own budget
  "minphase"  a as in "magnitude", delta = -Hilbert{a} (minimum phase; real-cepstrum folding)
  "perbin"    delta iid U(-eps, eps) on every band bin (f_lo <= f <= f_hi), 0 elsewhere: the per-bin,
              non-smooth ablation in the style of PhaseAT / phase-randomized surrogates

Budgets are max-norms of the curve on the rfft grid (the values the operator uses); the
best-shift removal in perturb() is applied afterwards and is not part of the budget (it only adds
a pure delay). All draws come from a torch.Generator on the CPU, in float64, one independent draw
per sample (and per lead), so results do not depend on the device or the runtime dtype.
"""
import math

import torch

from .basis import FS

FAMILIES = ("phase", "magnitude", "both", "minphase", "perbin")
NEPER_PER_DB = math.log(10) / 20


def db_to_log(db):
    """Gain in dB -> natural-log gain a (|H| = e^a): a = dB ln(10) / 20."""
    return db * NEPER_PER_DB


def log_to_db(a):
    """Natural-log gain a -> dB: 20 a / ln(10)."""
    return a / NEPER_PER_DB


def uniform(shape, generator, low=-1.0, high=1.0):
    """iid U(low, high) in float64 on the CPU from `generator`."""
    return low + (high - low) * torch.rand(shape, generator=generator, dtype=torch.float64)


def scale_to_max(coef, basis, bound):
    """Rescale coef (..., K) so that max_f |coef @ B| = bound on the rfft grid, per curve."""
    peak = basis.curve(coef).abs().amax(dim=-1, keepdim=True)
    return coef * (bound / peak.clamp_min(torch.finfo(coef.dtype).tiny))


def smooth_coef(batch, basis, bound, generator, n_leads=None):
    """U(-1, 1)^K coefficients (batch[, n_leads], K) rescaled so the curve's max |.| equals bound."""
    shape = (batch, basis.n_basis) if n_leads is None else (batch, n_leads, basis.n_basis)
    return scale_to_max(uniform(shape, generator), basis, bound)


def _folded_cepstrum(log_mag):
    """c_mp = w * irfft(a, n=N): the real cepstrum of a folded onto n >= 0 (the min-phase complex cepstrum)."""
    n = 2 * (log_mag.shape[-1] - 1)
    c = torch.fft.irfft(log_mag, n=n, dim=-1)
    w = torch.zeros(n, dtype=log_mag.dtype, device=log_mag.device)
    w[0] = w[n // 2] = 1.0
    w[1:n // 2] = 2.0
    return c * w


def minimum_phase_log_transfer(log_mag):
    """log H of the minimum-phase filter with log-gain a, via the real cepstrum: (..., F) real -> complex.

    On the N-point grid (N = 2 (F - 1)), with a extended evenly (a[N - k] = a[k]):
      c     = irfft(a, n=N)                         real cepstrum (real and even)
      c_mp  = c * w, w[0] = w[N/2] = 1, w[n] = 2 for 0 < n < N/2, w[n] = 0 for n > N/2  (fold onto n >= 0)
      log H = rfft(c_mp)
    Re log H = sum_n c_mp[n] cos(2 pi k n / N) = sum_n c[n] cos(2 pi k n / N) = a exactly (c is even).
    Im log H = -sum_{0 < n < N/2} 2 c[n] sin(2 pi k n / N) = -Hilbert{a} (rfft convention exp(-2 pi i k n / N)),
    exactly 0 at DC and Nyquist. log H has a causal (complex) cepstrum, so H = exp(log H) is causal and
    minimum phase up to time aliasing of the cepstrum, which is negligible for a smooth a.
    Differentiable.
    """
    return torch.fft.rfft(_folded_cepstrum(log_mag), dim=-1)


def minimum_phase(log_mag):
    """delta = -Hilbert{a}: the phase of the minimum-phase filter with log-gain a, (..., F) -> (..., F)."""
    return minimum_phase_log_transfer(log_mag).imag


def minimum_phase_group_delay(log_mag, fs=FS):
    """Group delay (s) of the minimum-phase filter, exact on the grid (no finite differences).

    log H(w) = sum_n c_mp[n] exp(-i w n) (w in rad/sample), so d(log H)/dw = -i sum_n n c_mp[n] exp(-i w n)
    and tau_g = -d(Im log H)/dw / fs = Re(rfft(n * c_mp[n])) / fs.
    """
    c_mp = _folded_cepstrum(log_mag)
    n = torch.arange(c_mp.shape[-1], dtype=c_mp.dtype, device=c_mp.device)
    return torch.fft.rfft(n * c_mp, dim=-1).real / fs


def sample(family, batch, basis, generator, eps=None, eps_db=None, n_leads=None, dtype=torch.float32,
           device="cpu"):
    """Draw one perturbation per sample. Returns dict(log_mag, phase, theta, phi); unused entries are None.

    eps    : phase budget in rad (families "phase", "both", "perbin")
    eps_db : magnitude budget in dB (families "magnitude", "both", "minphase")
    n_leads: None (lead-shared, (B, F)) or 8 / 12 (per lead, (B, n_leads, F))
    theta/phi are the spline coefficients (float64, CPU) behind phase/log_mag.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    need_eps = family in ("phase", "both", "perbin")
    need_db = family in ("magnitude", "both", "minphase")
    if (need_eps and eps is None) or (need_db and eps_db is None):
        raise ValueError(f"family {family!r} needs " + " and ".join(
            n for n, ok in (("eps", need_eps), ("eps_db", need_db)) if ok))

    theta = phi = log_mag = phase = None
    if family in ("phase", "both"):
        theta = smooth_coef(batch, basis, eps, generator, n_leads)
        phase = basis.curve(theta)
    if family in ("magnitude", "both", "minphase"):
        phi = smooth_coef(batch, basis, db_to_log(eps_db), generator, n_leads)
        log_mag = basis.curve(phi)
    if family == "minphase":
        phase = minimum_phase(log_mag)
    if family == "perbin":
        band = torch.as_tensor(basis.band)
        shape = (batch, basis.n_freqs) if n_leads is None else (batch, n_leads, basis.n_freqs)
        phase = torch.where(band, uniform(shape, generator, -eps, eps), torch.zeros(()).double())
    cast = (lambda t: None if t is None else t.to(dtype=dtype, device=device))
    return dict(log_mag=cast(log_mag), phase=cast(phase), theta=theta, phi=phi)
