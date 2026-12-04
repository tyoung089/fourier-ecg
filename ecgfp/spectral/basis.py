"""Cubic B-splines in u = ln f: the smooth frequency curves behind every spectral perturbation.

A curve is c(f) = sum_k coef_k B_k(f), k = 0 .. K-1 (phase delta in rad, or log-magnitude a in
nepers). The B_k are cubic B-splines in u = ln f on K + 4 knots, equally spaced in u:

    u_j = ln f_lo + j * (ln f_hi - ln f_lo) / (K + 3),   j = 0 .. K + 3,

so t_0 = f_lo and t_{K+3} = f_hi exactly, and consecutive knots have the constant ratio
r = (f_hi / f_lo)^(1 / (K + 3)) (K = 16, 0.67-150 Hz: r = 1.330).

No knot is repeated, and B_k has support [t_k, t_{k+4}]. Only the K splines whose support lies
inside [f_lo, f_hi] are used (no "clamped" boundary splines). Each B_k is C^2 at simple knots, so B_k
and its first two derivatives are 0 at t_k and t_{k+4}. Every curve therefore vanishes, with
d/df and d^2/df^2, at f_lo and at f_hi, and is identically 0 outside [f_lo, f_hi]:
- no phase jump at DC (a jump adds a Hilbert-transform component with a slowly decaying 1/t tail);
- nothing above 150 Hz.

Inside [t_3, t_K] the B_k sum to 1 (partition of unity), and they are >= 0 everywhere. A curve is
therefore bounded by max_k |coef_k|.

Derivatives with respect to f use the chain rule (u = ln f, du/df = 1/f):
    dB/df     = (1/f)   dB/du
    d^2B/df^2 = (1/f^2) (d^2B/du^2 - dB/du)

The splines are evaluated with the Cox-de Boor recursion (own code; tests cross-check it against
scipy.interpolate.BSpline), in float64 numpy. Torch copies are made per (dtype, device) on demand.
"""
import numpy as np
import torch

FS = 500.0
N_FFT = 7000          # 5000 samples + 2 x 1000 reflect padding (ecgfp.spectral.fourier)
F_LO, F_HI = 0.67, 150.0
N_BASIS = 16
DEGREE = 3


def rfft_freqs(n_fft=N_FFT, fs=FS):
    """Frequencies (Hz) of the n_fft // 2 + 1 rfft bins, float64: k * fs / n_fft."""
    return np.arange(n_fft // 2 + 1) * (fs / n_fft)


def bspline_basis(u, knots, degree=DEGREE, deriv=0):
    """All B-splines of `degree` on strictly increasing `knots`, and their u-derivatives.

    Returns an array (len(knots) - degree - 1, len(u)). B_{i,0}(u) = 1 on [t_i, t_{i+1}) (half
    open, so every spline is 0 at the last knot); then the Cox-de Boor recursion
        B_{i,p} = (u - t_i) / (t_{i+p} - t_i) B_{i,p-1} + (t_{i+p+1} - u) / (t_{i+p+1} - t_{i+1}) B_{i+1,p-1}
    and the derivative rule
        d/du B_{i,p} = p [B_{i,p-1} / (t_{i+p} - t_i) - B_{i+1,p-1} / (t_{i+p+1} - t_{i+1})],
    applied `deriv` times (deriv <= degree).
    """
    t = np.asarray(knots, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("knots must be strictly increasing")
    if not 0 <= deriv <= degree:
        raise ValueError(f"deriv must be in 0..{degree}")

    def basis(p):
        """B_{i,p}(u) for i = 0 .. len(t) - p - 2."""
        if p == 0:
            return ((u[None, :] >= t[:-1, None]) & (u[None, :] < t[1:, None])).astype(np.float64)
        b = basis(p - 1)
        n = len(t) - p - 1
        left = (u[None, :] - t[:n, None]) / (t[p:p + n] - t[:n])[:, None]
        right = (t[p + 1:p + 1 + n, None] - u[None, :]) / (t[p + 1:p + 1 + n] - t[1:1 + n])[:, None]
        return left * b[:n] + right * b[1:n + 1]

    def derivative(p, d):
        """d^d/du^d B_{i,p}(u)."""
        if d == 0:
            return basis(p)
        db = derivative(p - 1, d - 1)
        n = len(t) - p - 1
        return p * (db[:n] / (t[p:p + n] - t[:n])[:, None]
                    - db[1:n + 1] / (t[p + 1:p + 1 + n] - t[1:1 + n])[:, None])

    return derivative(degree, deriv)


class LogBSplineBasis:
    """K cubic B-splines in ln f with support inside [f_lo, f_hi], sampled on the rfft grid.

    Attributes (float64 numpy):
      freqs      (F,)     rfft bin frequencies, F = n_fft // 2 + 1, spacing fs / n_fft
      knots_hz   (K + 4,) knots t_0 = f_lo < ... < t_{K+3} = f_hi
      ratio               t_{j+1} / t_j
      band       (F,)     bool, f_lo <= f <= f_hi (the "band bins")
      B, dB, d2B (K, F)   B_k(f), dB_k/df (1/Hz), d^2B_k/df^2 (1/Hz^2) at the rfft bins
    """

    def __init__(self, n_fft=N_FFT, fs=FS, n_basis=N_BASIS, f_lo=F_LO, f_hi=F_HI):
        if not 0 < f_lo < f_hi <= fs / 2:
            raise ValueError("need 0 < f_lo < f_hi <= fs / 2")
        self.n_fft, self.fs, self.n_basis, self.f_lo, self.f_hi = n_fft, float(fs), n_basis, f_lo, f_hi
        self.knots_u = np.linspace(np.log(f_lo), np.log(f_hi), n_basis + DEGREE + 1)
        self.knots_u[0], self.knots_u[-1] = np.log(f_lo), np.log(f_hi)
        self.knots_hz = np.exp(self.knots_u)
        self.knots_hz[0], self.knots_hz[-1] = f_lo, f_hi
        self.ratio = float(np.exp(self.knots_u[1] - self.knots_u[0]))
        self.freqs = rfft_freqs(n_fft, fs)
        self.band = (self.freqs >= f_lo) & (self.freqs <= f_hi)
        self.B, self.dB, self.d2B = (self.evaluate(self.freqs, d) for d in range(3))
        self._torch = {}

    @property
    def n_freqs(self):
        return len(self.freqs)

    def evaluate(self, f, deriv=0):
        """d^deriv/df^deriv B_k(f), k = 0 .. K-1, at arbitrary frequencies f (Hz): array (K, len(f)).

        Exactly 0 for f <= f_lo and f >= f_hi (including f = 0), by the support property.
        """
        if deriv not in (0, 1, 2):
            raise ValueError("deriv must be 0, 1 or 2")
        f = np.atleast_1d(np.asarray(f, dtype=np.float64))
        out = np.zeros((self.n_basis, len(f)))
        inside = (f > self.f_lo) & (f < self.f_hi)
        fi = f[inside]
        u = np.log(fi)
        if deriv == 0:
            out[:, inside] = bspline_basis(u, self.knots_u, DEGREE, 0)
        elif deriv == 1:
            out[:, inside] = bspline_basis(u, self.knots_u, DEGREE, 1) / fi
        else:
            out[:, inside] = (bspline_basis(u, self.knots_u, DEGREE, 2)
                              - bspline_basis(u, self.knots_u, DEGREE, 1)) / fi ** 2
        return out

    def support_hz(self, k):
        """(t_k, t_{k+4}): the frequency interval where B_k is non-zero."""
        return self.knots_hz[k], self.knots_hz[k + DEGREE + 1]

    def center_hz(self, k):
        """t_{k+2}: the middle knot of B_k's support, where B_k peaks (in u)."""
        return self.knots_hz[k + 2]

    def local_spacing_hz(self, k):
        """Local knot spacing of B_k: the u-spacing ln r mapped to Hz at its centre, t_{k+2} ln r.

        This is the continuous analogue of "knot spacing" for a geometric knot sequence (df = f du).
        It lies between the two knot intervals adjacent to t_{k+2} (t_{k+2} (1 - 1/r) and t_{k+2} (r - 1))
        and equals the geometric mean of the four intervals of the support to 0.5 %.
        """
        return self.center_hz(k) * np.log(self.ratio)

    def matrix(self, deriv=0, dtype=torch.float32, device="cpu"):
        """The (K, F) basis matrix (deriv = 0), dB/df (1) or d^2B/df^2 (2) as a torch tensor (cached)."""
        key = (deriv, dtype, str(device))
        if key not in self._torch:
            m = (self.B, self.dB, self.d2B)[deriv]
            self._torch[key] = torch.as_tensor(m, dtype=dtype, device=device)
        return self._torch[key]

    def curve(self, coef, deriv=0):
        """sum_k coef[..., k] B_k on the rfft grid: (..., K) -> (..., F), in coef's dtype and device."""
        if coef.shape[-1] != self.n_basis:
            raise ValueError(f"last dim of coef must be K = {self.n_basis}, got {coef.shape[-1]}")
        return coef @ self.matrix(deriv, coef.dtype, coef.device)


_DEFAULT = {}


def default_basis(n_fft=N_FFT):
    """The project basis (K = 16, 0.67-150 Hz, 500 Hz) for a given FFT length, built once."""
    if n_fft not in _DEFAULT:
        _DEFAULT[n_fft] = LogBSplineBasis(n_fft=n_fft)
    return _DEFAULT[n_fft]
