"""PhaseAT-1D: a 1-D port of PhaseAT (MICCAI 2026; the authors' reference code phase_at.py) with the fixes below.

Reference algorithm (phase_at_attack / phase_at_step, update_mode="phase", direction_mode="adversarial",
mask_type="soft", color_mode="ycbcr" = luminance only):
    X = FFT(x)
    repeat K = 5 times (model in eval mode):
        G = dL/dX                      (autograd through x_adv = Re IFFT(X))
        g = Im(G conj X)               ("implicit phase gradient" = dL/d phi of X -> X e^{i phi})
        M = (|g| - min|g|) / (max|g| - min|g| + 1e-8)  per image and channel (soft saliency mask)
        X <- X exp(i eta M sign(g))    (sign step, masked)
    x_adv = Re IFFT(X)
    curriculum (phase_scheduler): no attack for warmup_epochs, then a linear ramp of the step size and of
    the adversarial loss weight.

This port, on a standardised 12-lead record x (B, 12, T = 5000) at 500 Hz:
    X = rfft(x, n=T) per lead, on the circular, UNPADDED 10-s record (as the reference: no padding)
    delta (B, F = T/2 + 1): ONE phase per rfft bin shared by all 12 leads (the ECG analogue of the
        luminance-only mode; keeps III = II - I etc. exactly), delta = 0 on the DC and Nyquist bins
    x_adv(delta) = irfft(X * exp(i delta), n=T)
    repeat K = 5 times (model in eval mode, parameters frozen):
        g = dL/d delta by autograd      (= sum over leads of Im(G conj X e^{i delta}) for the interior bins:
                                         the reference's implicit identity)
        M = (|g| - min|g|) / (max|g| - min|g|), min/max over the interior bins of each record
        delta <- clip(delta + eta M sign(g), -eps, eps), DC and Nyquist reset to 0
    x' = x_adv(delta)
    eps = pi/12 (15 deg = 2 pi/24, PhaseAT README's phase budget), eta = 2.5 eps / K, K = 5.
    Schedule: no adversarial term for 5 epochs, then eps (and eta) ramp linearly over 5 epochs.
    Loss: 0.5 BCE(x) + 0.5 BCE(x').

Every deviation from the reference, and why:
 1. Explicit projection |delta| <= eps after every step. The reference has none: its only bound is
    K eta max(M), i.e. up to 5 x 0.4 = 2 rad at its default step.
 2. Real FFT with Hermitian correctness: delta lives on the rfft bins, and irfft(n=T) makes x' real by
    construction; DC and Nyquist are fixed at 0 (their coefficients are real; rotating them and discarding
    the imaginary part, as fft2 + .real does, changes their magnitude). The reference uses fft2 + .real.
    Its sign steps do stay Hermitian on conjugate pairs (Im(G conj X) is odd under k -> N-k for a real
    loss), but not (a) on the self-conjugate bins (DC, Nyquist), where Im(G conj X) is 0 up to rounding
    and sign() of that rounding noise decides the step - negligible under the soft mask (M ~ 0 there),
    a full rotation with mask "none" - nor (b) under random_init_phase, whose noise is drawn
    independently for k and N-k.
 3. The phase gradient is taken by autograd w.r.t. delta instead of the closed form Im(G conj X); the two
    are identical (tested), and the rfft parametrisation updates each conjugate pair k, N-k once.
 4. Step size: eta = 2.5 eps / K (Madry's rule, as our PGD), i.e. 0.131 rad at full budget. The reference
    ramps eta from 0.1 to 0.4 rad with no eps; with the projection added, eta = 0.4 > eps would put every
    bin with M > 0.65 on the bound after one step.
 5. Schedule: warm-up 5 epochs as in the reference (PHASE_WARMUP_EPOCHS = 5), then a 5-epoch linear ramp of
    eps (eta follows); the reference ramps the step over 15 of its 20 epochs from 25% (0.1/0.4) and also
    ramps its loss weight lambda 0.1 -> 0.7.
 6. Loss: the paper's lambda L(x) + (1 - lambda) L(x') with lambda = 0.5 for all methods; the reference code
    uses L(x) + lambda L(x') (main.py:337).
 7. Soft mask: the reference adds an absolute 1e-8 to the denominator, which is not scale invariant (it
    depends on the loss reduction and the input units); we divide by (max - min) and set M = 0 only when
    max - min is not positive. Min/max run over the interior bins (DC/Nyquist are not perturbed).
 8. No clamp of x_adv (the reference clamps normalised images to [-2, 2.6]; an ECG has no such range).
 9. No random phase start: the reference function's default is random_init_phase=False (its CLI flag is
    missing from args.py, so main.py cannot set it).
10. Model selection on the source validation set (PTB-XL fold 9), never on the target domain (the
    reference saves the checkpoint with the best accuracy on VAL_HOSPITALS, the held-out hospital).
11. The attack loss is summed over samples (the reference: mean); sign(g) and M are invariant to this
    positive factor. Parameters are frozen during the attack (same input gradients, no weight gradients).
12. 1-D time signal per lead with lead-shared phase (images: 2-D FFT per channel of the Y channel).
Standardised vs uV: DC is not perturbed and sign / M are scale invariant, so the attack and x' are the same
in either unit (base.py).
"""
import math

import torch

from ecgfp.spectral.basis import FS
from ecgfp.spectral.fourier import freq_grid, interior_mask

from .base import attack_grad, attack_mode

EPS_RAD = math.pi / 12
STEPS = 5
STEP_FRAC = 2.5

CONFIG = dict(fft="rfft n=T, circular, unpadded", delta="lead-shared, per bin, DC/Nyquist = 0",
              mask="soft (min-max of |dL/d delta| over interior bins)", direction="sign",
              step_rule="eta = 2.5 eps / K", projection="clip every step", random_init=False, clamp=None)


def rotate(X, delta, n):
    """irfft(X * exp(i delta), n): X (B, L, F) complex, delta (B, F) lead-shared real."""
    with torch.autocast(X.device.type, enabled=False):
        rot = torch.polar(torch.ones_like(delta), delta)
        return torch.fft.irfft(X * rot[:, None, :], n=n, dim=-1)


def soft_mask(s, inner):
    """(s - min) / (max - min) per record over the bins where inner is True; 0 elsewhere. s (B, F) >= 0."""
    big = torch.finfo(s.dtype).max
    lo = torch.where(inner, s, torch.full_like(s, big)).amin(dim=-1, keepdim=True)
    hi = torch.where(inner, s, torch.full_like(s, -big)).amax(dim=-1, keepdim=True)
    span = hi - lo
    m = torch.where(span > 0, (s - lo) / torch.where(span > 0, span, torch.ones_like(span)), torch.zeros_like(s))
    return m * inner


def band_mask(T, band, dtype=torch.float64, device="cpu"):
    """(F,) bool: the interior rfft bins (DC and Nyquist excluded) with lo <= f < hi Hz (band = (lo, hi); None =
    every interior bin). x is at FS = 500 Hz, so the bins are FS / T apart (0.1 Hz for 10 s)."""
    inner = interior_mask(T // 2 + 1, dtype, device).bool()
    if band is None:
        return inner
    f = freq_grid(T, FS, dtype, device)
    return inner & (f >= band[0]) & (f < band[1])


def phaseat_attack(model, x, y, eps, steps=STEPS, step_size=None, amp=False, record=False, mask=None, band=None):
    """-> (x', info). The model must already be in attack mode (base.attack_mode).
    info: per-step losses, fp32 fallbacks, the final delta, and with record=True every intermediate delta.
    mask: class mask of the attack objective (base.per_sample_bce; None = all classes).
    band: (lo, hi) Hz: delta = 0 outside lo <= f < hi, the soft mask is min-max over the band's bins
    (None = all interior bins, the original PhaseAT-1D)."""
    step_size = STEP_FRAC * eps / steps if step_size is None else step_size
    T = x.shape[-1]
    dt = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype   # fp32 in training
    with torch.autocast(x.device.type, enabled=False):
        X = torch.fft.rfft(x.to(dt), dim=-1)
    inner = band_mask(T, band, dt, x.device)
    delta = torch.zeros(x.shape[0], X.shape[-1], dtype=dt, device=x.device)
    losses, deltas, n_fb, n_bad = [], [], 0, 0
    twin = lambda d: rotate(X, d, T)  # noqa: E731
    for _ in range(steps):
        per, g, st = attack_grad(model, twin, delta, y, amp, mask=mask)
        losses.append(per)
        n_fb += st == 1
        n_bad += st == 2
        m = soft_mask(g.abs(), inner)
        delta = (delta + step_size * m * torch.sign(g)).clamp(-eps, eps) * inner
        if record:
            deltas.append(delta.clone())
    info = dict(losses=losses, n_fallback=n_fb, n_nonfinite=n_bad, delta=delta.detach())
    if record:
        info["deltas"] = deltas
    return rotate(X, delta, T).detach(), info


class PhaseAT1D:
    adversarial = True
    twin_mask = None      # class mask of the attack objective; None = all classes

    def __init__(self, eps_rad=EPS_RAD, steps=STEPS, step_frac=STEP_FRAC, amp=False, band=None):
        self.eps, self.steps, self.step_frac, self.amp = float(eps_rad), steps, step_frac, amp
        self.band = None if band is None else (float(band[0]), float(band[1]))
        self.n_fallback = self.n_nonfinite = 0

    def __call__(self, model, x, y, strength=1.0):
        eps = self.eps * strength
        if eps <= 0:
            return x
        with attack_mode(model):
            x2, info = phaseat_attack(model, x, y, eps, self.steps, self.step_frac * eps / self.steps, amp=self.amp,
                                      mask=self.twin_mask, band=self.band)
        self.n_fallback += info["n_fallback"]
        self.n_nonfinite += info["n_nonfinite"]
        return x2
