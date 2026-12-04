"""Adversarial analytic-band local-phase twin, the "wavelet twin" (--aug wavelet).

A time-frequency twin: each frequency band's waves may be moved slightly earlier or later, by a different amount at
different moments, with one phase field per band for all 12 leads.

Bands. A smooth partition of unity: S(f; e) rises from 0 at e/w to 1 at e w as a raised cosine in
ln f (w = 1.3); with edges e_0 < ... < e_8 = (0.67, 1.5, 3, 5, 8, 13, 20, 35, 60) Hz,
    G_lo = 1 - S(.; e_0),   G_b = S(.; e_(b-1)) - S(.; e_b)  (b = 1..8),   G_hi = S(.; e_8);
the G's are >= 0 and sum to 1 exactly (telescoping); G_b = 0 at DC and at Nyquist.
Analysis (once per batch, no gradient): mirror-pad 5 s (P = 2500 samples; the slowest band's filter is longer than a
2-s pad: 2 s vs 5 s changed the prototype twin by <= 6.5 uV at the ends), N = T + 2P = 10000,
    z_(l,b)(t) = ifft_N[ 2 1{f > 0} G_b(|f|) fft_N(pad x_l) ](t), cropped to the record:
the ANALYTIC band signal (|z| = the band's local envelope, arg z = its local phase); Re z_(l,b) is exactly the band part
of x_l, and x_l = r_l + sum_b Re z_(l,b) with r the untouched rest (< ~0.67 Hz incl. DC, > ~60 Hz incl. Nyquist).
Twin
    x'_l(t) = r_l(t) + sum_b Re{ z_(l,b)(t) e^(i phi_b(t)) } = x_l(t) + sum_b Re{ z_(l,b)(t) (e^(i phi_b(t)) - 1) },
    phi_b(t) = m_b(t) sum_k theta_(b,k) beta3((t - c_(b,k)) / h_b),   h_b = fs / f_c,b,   f_c,b = sqrt(e_(b-1) e_b).
It is computed as x + sum_b [-2 Re z sin^2(phi/2) - Im z sin(phi)] (the second form): where phi = 0 for every band
(theta = 0, or m_b = 0 for every b) the change is exactly 0 in floating point, whatever the band's time scale, because
nothing after the analysis mixes different moments (no synthesis filter); likewise band b's own term where m_b = 0.
beta3: the uniform cubic B-spline, knots one band-centre cycle apart, centres (k - 1) h_b, k = 0..K_b - 1,
K_b = ceil((T - 1) / h_b) + 3 (14, 25, 42, 67, 105, 165, 268, 462 = 1148 knots per record; PhaseAT has 593 bins in
0.67-60 Hz). The B-splines are >= 0 and sum to 1 on the record, so
|phi_b(t)| <= m_b(t) max_k |theta_(b,k)|: the box |theta_(b,k)| <= eps_b is an EXACT per-band bound and its projection
is a clip. m_b: a time mask, m_b = 1 in this code (no time mask), so phi_b(t) = sum_k theta_(b,k) beta3(...).
One phase field for all leads = the same linear operator on every lead: III = II - I etc. are kept.

Budget in clinical units (level = s, a scale on all eps_b). A local turn by phi of a component of
frequency f moves it earlier by phi / (2 pi f), so a local shift d at the band centre is eps_b = 2 pi f_c,b d:
    bands with hi edge <= 3 Hz (0.67-1.5, 1.5-3): 45 deg (their own time scale is about one beat; the angle is the
        meaningful unit there)
    3-8 Hz (3-5, 5-8): 2 ms (2.8, 4.6 deg)        P-wave speed; the PR tolerance is 12.3 ms
    >= 8 Hz (8-13 .. 35-60): 1 ms (3.7 .. 16.5 deg)   QRS speed: each R moves <= ~1 ms, an RR changes <= 2 ms
Size: |x' - x| <= sum_b |z_b| 2 |sin(phi_b / 2)| <= sum_b |z_b| |phi_b|: a band changes only where it has energy,
by at most its own local size times the angle (PhaseAT's per-bin turn moves QRS energy into quiet stretches).

Attack (K = 5; model in eval mode with frozen parameters, base.attack_mode; fp16-safe gradients, base.attack_grad)
    theta_0 = 0 (no random start)
    repeat K times: g = dL/dtheta (the per-sample BCE over all classes, as every attack)
                    theta <- clip(theta + eta_b sign(g), -eps_b, eps_b),   eta_b = 2.5 eps_b / K (Madry's rule)
    feasibility: max |theta_(b,k)| <= eps_b exactly (float64; RuntimeError otherwise).
dL/dphi_b(t) = -sum_l g_l(t) Im{z_(l,b)(t) e^(i phi_b(t))} (g = dL/dx'); autograd computes it (tested).

Units. x is the standardised model input (base.py). The constant -mean/std of the standardisation is DC, which is in the
untouched residual, and every z_b of x_std is z_b(x_uV) / std: twin(x_std) = (twin(x_uV) - mean) / std (tested).
Precision. Analysis and twin run in fp32 (complex64 FFTs) with autocast disabled; theta is float64 so the clip and the
feasibility check are exact; the model forward may run under AMP inside base.attack_grad.
Cost. Per batch one rfft and 8 inverse FFTs of (B, 12, 10000) (no gradient); per attack step a pointwise sin/cos and an
8-band sum over (B, 12, 8, T) plus (B, 1148) x (1148, T) in the phase field, and their backward. The analytic signals
(B, 12, 8, 5000) are held as two fp32 tensors (0.49 GB at B = 128).
Warm-up and ramp: s is multiplied by base.ramp (methods.strength), as the other attacks' budgets.
"""
import math

import torch
import torch.nn.functional as F

from .base import FS, attack_grad, attack_mode

EDGES = (0.67, 1.5, 3.0, 5.0, 8.0, 13.0, 20.0, 35.0, 60.0)    # Hz
WIDTH = 1.3                # crossover from e / w to e w, raised cosine in ln f
PAD = 2500                 # mirror pad, samples (5 s)
SLOW_DEG, MID_MS, FAST_MS = 45.0, 2.0, 1.0
SLOW_HI, FAST_LO = 3.0, 8.0     # band hi edge <= SLOW_HI: angle budget; band lo edge >= FAST_LO: FAST_MS; else MID_MS
KNOTS_PER_CYCLE = 1.0
SCALE = 1.0                # default level s
STEPS = 5
STEP_FRAC = 2.5
COEF_DTYPE = torch.float64
N_SAMPLES = 5000

# Recorded in each run's configuration and hashed (cfg_hash), so the text is kept exactly as it was trained with
# (m(t) is the time mask of the docstring, 1 here)
CONFIG = dict(bands_hz=list(EDGES), crossover=f"raised cosine in ln f from e/{WIDTH} to e*{WIDTH} (partition of unity)",
              analysis=f"analytic band signals z_b = ifft(2 1[f > 0] G_b fft(mirror_pad(x))), pad {PAD} samples (5 s), "
                       "once per batch; residual (< 0.67 Hz incl. DC, > 60 Hz) unchanged",
              twin="x' = x + sum_b Re{z_b (exp(i phi_b) - 1)}, phi_b lead-shared",
              phase_field="phi_b(t) = m(t) sum_k theta_bk beta3((t - c_bk) / h_b), cubic B-splines one band-centre "
                          "cycle apart (1148 knots / 10 s)",
              budget=dict(slow=dict(bands=f"hi edge <= {SLOW_HI:g} Hz", angle_deg=SLOW_DEG),
                          mid=dict(bands=f"{SLOW_HI:g}-{FAST_LO:g} Hz", local_shift_ms=MID_MS),
                          fast=dict(bands=f"lo edge >= {FAST_LO:g} Hz", local_shift_ms=FAST_MS),
                          rule="eps_b = s * (angle, or 2 pi f_c,b * shift at the band centre f_c,b = sqrt(lo hi)); "
                               "box |theta_bk| <= eps_b = exact bound on |phi_b(t)|"),
              init="theta init 0 (no random start)", direction="sign steps on theta",
              step_rule="eta_b = 2.5 eps_b / K", projection="clip to the box every step", coef_dtype="float64")


def crossover(f, e, w=WIDTH):
    """S(f; e): 0 for f <= e / w, 1 for f >= e w, raised cosine in ln f in between."""
    u = ((torch.log(f.clamp_min(1e-12)) - math.log(e / w)) / (2 * math.log(w))).clamp(0, 1)
    return 0.5 - 0.5 * torch.cos(math.pi * u)


def partition(fabs, edges=EDGES, w=WIDTH):
    """(nb + 2, F): [G_lo, G_1 .. G_nb, G_hi] on |f| (Hz); the rows sum to 1 exactly."""
    S = [crossover(fabs, e, w) for e in edges]
    return torch.stack([1 - S[0]] + [S[i] - S[i + 1] for i in range(len(edges) - 1)] + [S[-1]])


def centres(edges=EDGES):
    """Band centres f_c,b = sqrt(lo hi) (Hz)."""
    return [math.sqrt(a * b) for a, b in zip(edges[:-1], edges[1:])]


def band_eps(scale=SCALE, edges=EDGES):
    """(nb,) float64: the per-band angle bound eps_b (rad) at level s = scale: s x (45 deg,
    2 ms or 1 ms of local shift at the band centre)."""
    out = []
    for lo, hi, fc in zip(edges[:-1], edges[1:], centres(edges)):
        if hi <= SLOW_HI:
            out.append(math.radians(SLOW_DEG))
        else:
            out.append(2 * math.pi * fc * (FAST_MS if lo >= FAST_LO else MID_MS) / 1e3)
    return torch.tensor(out, dtype=COEF_DTYPE) * float(scale)


def _working_dtype(x):
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype


def analyze(x, edges=EDGES, pad=PAD, fs=FS, residual=False):
    """x (B, L, T) -> (Re z, Im z), each (B, L, nb, T) in x's working dtype (fp32 for fp32/fp16); with residual=True also
    r (B, L, T). No gradient. One rfft of the padded record; per band an inverse FFT of the one-sided spectrum (length N:
    the negative frequencies are zero, so the result is the analytic signal)."""
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        x = x.to(_working_dtype(x))
        T = x.shape[-1]
        xp = F.pad(x, (pad, pad), mode="reflect")
        N = xp.shape[-1]
        X = torch.fft.rfft(xp, dim=-1)
        G = partition(torch.fft.rfftfreq(N, d=1 / fs, dtype=torch.float64, device=x.device), edges).to(x.dtype)
        zr = x.new_empty(*x.shape[:-1], len(edges) - 1, T)
        zi = torch.empty_like(zr)
        for b in range(len(edges) - 1):
            z = torch.fft.ifft(X * (2 * G[b + 1]), n=N, dim=-1)[..., pad:pad + T]
            zr[..., b, :], zi[..., b, :] = z.real, z.imag
        if not residual:
            return zr, zi
        r = torch.fft.irfft(X * (G[0] + G[-1]), n=N, dim=-1)[..., pad:pad + T]
        return zr, zi, r


def change(zr, zi, phi):
    """x' - x = sum_b Re{z_b (e^(i phi_b) - 1)} = sum_b (-2 Re z_b sin^2(phi_b / 2) - Im z_b sin phi_b), (B, L, T).
    phi (B, nb, T) lead-shared, or (B, L, nb, T) per lead (negative control only)."""
    if phi.dim() == 3:
        phi = phi[:, None]
    h = torch.sin(0.5 * phi)
    return -(2 * zr * (h * h)).sum(dim=-2) - (zi * torch.sin(phi)).sum(dim=-2)


def beta3(u):
    """The uniform cubic B-spline (support |u| < 2, peak 2/3 at 0)."""
    a = u.abs()
    return torch.where(a < 1, 2 / 3 - a ** 2 + a ** 3 / 2, torch.where(a < 2, (2 - a) ** 3 / 6, torch.zeros_like(a)))


def time_basis(T, h, dtype=torch.float32, device="cpu"):
    """(K, T) cubic B-splines with spacing h samples, centres (k - 1) h, K = ceil((T - 1) / h) + 3: >= 0, sum to 1 on
    every sample 0..T-1 (the splines that overlap the record are all present)."""
    K = int(math.ceil((T - 1) / h)) + 3
    t = torch.arange(T, dtype=torch.float64, device=device)
    c = (torch.arange(K, dtype=torch.float64, device=device) - 1) * h
    return beta3((t[None, :] - c[:, None]) / h).to(dtype)


class PhaseField:
    """theta (B, K) (K = sum_b K_b, band-major) -> phi (B, nb, T) = [theta_b @ basis_b](t)."""

    def __init__(self, T=N_SAMPLES, edges=EDGES, fs=FS, knots_per_cycle=KNOTS_PER_CYCLE, dtype=torch.float32,
                 device="cpu"):
        self.h = [fs / (fc * knots_per_cycle) for fc in centres(edges)]
        self.basis = [time_basis(T, h, dtype, device) for h in self.h]
        self.K = [b.shape[0] for b in self.basis]
        self.T, self.dtype = T, dtype

    def __call__(self, theta):
        th = theta.split(self.K, dim=-1)
        phi = torch.stack([t.to(b.dtype) @ b for t, b in zip(th, self.basis)], dim=1)
        return phi

    def knot_eps(self, eps_b):
        """(K,) the per-knot bound from the per-band eps_b (nb,)."""
        return eps_b.repeat_interleave(torch.tensor(self.K, device=eps_b.device))


_FIELDS = {}


def field_for(T, device, dtype=torch.float32, edges=EDGES):
    """A cached PhaseField per (T, device, dtype, edges)."""
    key = (T, str(device), dtype, tuple(edges))
    if key not in _FIELDS:
        _FIELDS[key] = PhaseField(T, edges=edges, dtype=dtype, device=device)
    return _FIELDS[key]


def twin(x, theta, z=None):
    """x' (x's working dtype) for theta (B, K) any float dtype (differentiable); z = analyze(x) if given."""
    zr, zi = analyze(x) if z is None else z
    with torch.autocast(x.device.type, enabled=False):
        xw = x.to(zr.dtype)
        return xw + change(zr, zi, field_for(x.shape[-1], x.device, zr.dtype)(theta))


def project(theta, eps):
    """The box projection: clip each knot to |theta_bk| <= eps_bk (the exact Euclidean projection onto the box)."""
    return torch.minimum(torch.maximum(theta, -eps), eps)


def wavelet_attack(model, x, y, scale, steps=STEPS, step_frac=STEP_FRAC, amp=False, mask=None, record=False):
    """-> (x', info). The model must already be in attack mode (base.attack_mode). scale > 0.
    info: per-step losses (before each step), fp32 fallbacks, theta (B, K) float64, eps_b (nb,), on_box_frac (B,) (share
    of knots with |theta| = eps_b), and with record=True theta after every step. mask: the class mask of the
    attack objective (None = all classes)."""
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    z = analyze(x)
    fld = field_for(x.shape[-1], x.device, z[0].dtype)
    eps_b = band_eps(scale).to(x.device)
    eps = fld.knot_eps(eps_b)
    eta = step_frac * eps / steps
    theta = torch.zeros(x.shape[0], sum(fld.K), dtype=COEF_DTYPE, device=x.device)
    losses, thetas, n_fb, n_bad = [], [], 0, 0
    for _ in range(steps):
        per, g, st = attack_grad(model, lambda th: twin(x, th, z), theta, y, amp, mask=mask)
        losses.append(per)
        n_fb += st == 1
        n_bad += st == 2
        theta = project(theta + eta * torch.sign(g).to(COEF_DTYPE), eps)
        if record:
            thetas.append(theta.clone())
    if not bool((theta.abs() <= eps).all()):
        raise RuntimeError(f"wavelet: infeasible twin, max |theta| / eps {float((theta.abs() / eps).max()):.9g}")
    with torch.no_grad():
        x2 = twin(x, theta, z)
    info = dict(losses=losses, n_fallback=n_fb, n_nonfinite=n_bad, theta=theta, eps_b=eps_b,
                on_box_frac=(theta.abs() == eps).to(COEF_DTYPE).mean(dim=-1))
    if record:
        info["thetas"] = thetas
    return x2.detach(), info


class Wavelet:
    adversarial = True
    twin_mask = None      # class mask of the attack objective; None = all classes

    def __init__(self, scale=SCALE, steps=STEPS, step_frac=STEP_FRAC, amp=False):
        self.scale, self.steps, self.step_frac, self.amp = float(scale), steps, step_frac, amp
        self.n_fallback = self.n_nonfinite = 0
        self.last = None

    def __call__(self, model, x, y, strength=1.0):
        s = self.scale * strength
        if s <= 0:
            return x
        with attack_mode(model):
            x2, info = wavelet_attack(model, x, y, s, self.steps, self.step_frac, amp=self.amp, mask=self.twin_mask)
        self.n_fallback += info["n_fallback"]
        self.n_nonfinite += info["n_nonfinite"]
        self.last = dict(theta=info["theta"], on_box_frac=info["on_box_frac"],
                         level_scale=torch.full_like(info["on_box_frac"], s))
        return x2

    def first_batch_extra(self):
        """First-batch diagnostics (methods.train_step): share of knots on the box face."""
        out = dict(fb_on_box_frac_mean=float(self.last["on_box_frac"].mean()),
                   fb_level_scale=float(self.last["level_scale"][0]))
        return out
