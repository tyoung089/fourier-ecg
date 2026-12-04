"""Shared pieces of the perturbation methods.

Units. The model input is x_std = (x_uV - m) / s with ONE global mean m = -0.78 uV and std s = 235.59 uV
(norm_stats.json, PTB-XL folds 1-8; ecgfp.data.dataset). Every method receives and returns standardised
batches; where a method is defined in uV it converts with Norm. Why perturbing x_std is the same as
perturbing x_uV, method by method:
  - spectral families (rand), PhaseAT-1D: they change only bins f > 0 (H = 1 at DC), and x_std differs
    from x_uV / s only at DC (a constant -m / s). A linear filter with H(0) = 1 maps the constant to
    itself, so filter(x_std) = (filter(x_uV) - m) / s exactly. The best-shift fit tau* uses band bins
    only (f >= 0.67 Hz), where X_std = X_uV / s: the 1/s^2 in its weights cancels. PhaseAT's step uses
    sign(dL/d delta) and a min-max normalised saliency: both invariant to the 1/s scale of the input.
  - lead algebra: x_std violates III = II - I by the constant m / s (one global mean for all leads), so a
    method that RECOMPUTES the limb leads (standard augmentation) must do so in uV: it converts
    x_std -> uV -> method -> x_std. Lead-shared linear filters and PhaseAT-1D map the constant
    violation to itself, so their x' is exactly lead-consistent in uV.
  - PGD: additive, so a uV budget eps is eps / s in standardised units (translation invariant).
  - standard augmentation: defined in uV (scaling is about 0 uV, not about m), so it converts explicitly.

Attacks (pgd, phaseat, wavelet, wavelet-mag, wavelet-both) run with the model in eval mode (BatchNorm running
statistics, no dropout) and
its parameters frozen (requires_grad False: autograd then computes input gradients only, no weight
gradients), then the previous state is restored. Under AMP the forward pass runs in fp16; the attack loss
is multiplied by LOSS_SCALE = 2^12 before autograd.grad (fp16 gradients of a small loss can underflow) and
divided again afterwards; if any gradient is non-finite (fp16 overflow) the step's gradient is recomputed
in fp32 for the whole batch and the event is counted.

Class mask (the mask argument; None, i.e. every class, in all settings of this code): the attack objective may
count only some classes. The masked loss is a class mask inside the same per-class mean: BCE summed over the
masked classes divided by the TOTAL number of classes C (per_sample_bce(..., mask)), so every kept class has
exactly the weight it has in the unmasked mean (no re-normalisation to a mean over the kept classes), and
mask = all ones is the unmasked loss up to rounding. mask=None is the unmasked code path, unchanged.
"""
import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from ecgfp.spectral.diagnostics import aligned_relative_rms

FS = 500.0
LOSS_SCALE = 2.0 ** 12
LAMBDA = 0.5  # weight of the clean term: loss = LAMBDA BCE(x) + (1 - LAMBDA) BCE(x')


class Norm:
    """The dataset's global standardisation: x_std = (x_uV - mean) / std."""

    def __init__(self, mean_uV, std_uV):
        self.mean, self.std = float(mean_uV), float(std_uV)

    def to_uv(self, x):
        return x * self.std + self.mean

    def from_uv(self, x):
        return (x - self.mean) / self.std


def seed_for(*keys):
    """A 63-bit seed from integer keys (numpy SeedSequence: well-mixed, order-sensitive)."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(2, np.uint64)[0] >> np.uint64(1))


def cpu_generator(*keys):
    return torch.Generator().manual_seed(seed_for(*keys))


def device_generator(device, *keys):
    return torch.Generator(device=device).manual_seed(seed_for(*keys))


def uniform(shape, gen, low, high, device=None, dtype=torch.float32):
    """iid U(low, high) from gen (its device decides where the draw happens), cast to dtype on device."""
    u = torch.rand(shape, generator=gen, device=gen.device, dtype=torch.float32 if gen.device.type != "cpu"
                   else torch.float64)
    return (low + (high - low) * u).to(device=device or gen.device, dtype=dtype)


def ramp(epoch, warmup_epochs, ramp_epochs):
    """Budget multiplier for 1-based `epoch`: 0 for epochs <= warmup (no adversarial term), then a linear
    ramp (epoch - warmup) / ramp_epochs over the next ramp_epochs epochs, then 1.
    warmup 5, ramp 5: epochs 1-5 -> 0; 6, 7, 8, 9, 10 -> 0.2, 0.4, 0.6, 0.8, 1.0; >= 11 -> 1."""
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, (epoch - warmup_epochs) / ramp_epochs))


@contextmanager
def attack_mode(model):
    """model.eval() with frozen parameters inside the block; training mode and requires_grad restored after."""
    was_training = model.training
    flags = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, f in zip(model.parameters(), flags):
            p.requires_grad_(f)
        model.train(was_training)


def per_sample_bce(logits, y, mask=None):
    """(B,): BCE-with-logits averaged over classes, per sample (fp16/bf16 logits in fp32, fp64 kept).
    mask (C,) of 0/1: sum over the classes with mask 1, divided by the TOTAL class count C (module docstring)."""
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    per = F.binary_cross_entropy_with_logits(logits, y.to(logits.dtype), reduction="none")
    if mask is None:
        return per.mean(dim=1)
    return (per * mask.to(per.dtype)).sum(dim=1) / per.shape[1]


def attack_grad(model, build, var, y, amp, loss_scale=LOSS_SCALE, mask=None):
    """Gradient of sum_b loss_b(model(build(var))) w.r.t. var (the attack variable), fp32.

    The sum over samples (not the mean) keeps each sample's gradient independent of the batch size; it is
    the same up to a positive factor as the gradient of the mean loss, and every method uses only signs or
    a min-max normalisation of it. Returns (per-sample losses before the step (B,), grad, status):
    status 0 = finite, 1 = non-finite under fp16 and recomputed in fp32, 2 = still non-finite in fp32 (the
    offending entries are set to 0, i.e. no step there; callers count it - it signals a bug or a diverged
    model, never expected). mask: the class mask of per_sample_bce (None = all classes).
    """
    def run(use_amp):
        v = var.detach().requires_grad_(True)
        with torch.autocast(var.device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(build(v))
        per = per_sample_bce(logits, y, mask)
        (g,) = torch.autograd.grad(per.sum() * loss_scale, v)
        return per.detach(), g.float() / loss_scale

    per, g = run(amp)
    status = 0
    if amp and not bool(torch.isfinite(g).all()):
        status = 1
        per, g = run(False)
    if not bool(torch.isfinite(g).all()):
        status = 2
        g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    return per, g, status


@torch.no_grad()
def eval_losses(model, x, y, amp, mask=None):
    """Per-sample BCE of x in eval mode (BN running statistics, no dropout), training mode restored."""
    with attack_mode(model):
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        return per_sample_bce(logits, y, mask)


@torch.no_grad()
def aligned_rms_uv(x_std, x2_std, norm, max_records=None):
    """Aligned relative RMS (diagnostics.aligned_relative_rms: min over |tau| <= 20 ms, samples [10, 4990))
    of x' vs x per record, in uV with x's per-lead mean removed from both, (B,) fp32."""
    if max_records is not None:
        x_std, x2_std = x_std[:max_records], x2_std[:max_records]
    with torch.autocast(x_std.device.type, enabled=False):
        x = norm.to_uv(x_std.float())
        x2 = norm.to_uv(x2_std.float())
        mu = x.mean(dim=-1, keepdim=True)
        r, _ = aligned_relative_rms(x - mu, x2 - mu)
    return r


def eps_in_std(eps_uV, norm):
    """A uV amplitude budget in standardised units."""
    return float(eps_uV) / norm.std


def deg(rad):
    return rad * 180.0 / math.pi
