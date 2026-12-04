"""Time-domain L-inf PGD (Madry et al., ICLR 2018), the time-domain adversarial-training baseline.

    delta_0 ~ U(-eps, eps) iid per sample, lead and time step        (uniform random start)
    delta_{k+1} = clip(delta_k + eta sign(grad_delta L(x + delta_k)), -eps, eps),  k = 0..K-1
    x' = x + delta_K
K = 5, eta = 2.5 eps / K (Madry's step rule). The module default eps = 25 uV (EPS_UV) is the IEC amplitude / ST
tolerance, i.e. no sample moves by
more than the smallest amplitude change the standard tolerates. In standardised units eps / 235.59 uV
(norm_stats.json global std) = 0.1061. ecgfp.train uses eps = 3.33 uV by default, the strength of the report's setting
(methods.DEFAULT_LEVEL). The perturbation is per lead and per sample, as in Madry's PGD
(it does not keep III = II - I exactly; each of the four relations is off by at most 3 eps).
Attack in eval mode with frozen parameters (base.attack_mode); fp16-safe gradients (base.attack_grad).
"""
import torch

from .base import attack_grad, attack_mode, device_generator, eps_in_std

EPS_UV = 25.0
STEPS = 5
STEP_FRAC = 2.5          # eta = STEP_FRAC * eps / K

CONFIG = dict(norm="linf", random_start="uniform", step_rule="eta = 2.5 eps / K", projection="clip every step")


def pgd_attack(model, x, y, eps, steps=STEPS, step_size=None, gen=None, amp=False, mask=None):
    """-> (x', info): x' within the L-inf ball of radius eps (standardised units) around x.
    The model must already be in attack mode (base.attack_mode). info: per-step losses, fp32 fallbacks, the
    final attack variable. mask: class mask of the attack objective (base.per_sample_bce; None = all classes)."""
    step_size = STEP_FRAC * eps / steps if step_size is None else step_size
    dev = gen.device if gen is not None else x.device
    shape = x.shape
    perturb = lambda d: x + d
    delta = (2 * torch.rand(shape, generator=gen, device=dev, dtype=x.dtype).to(x.device) - 1) * eps
    losses, n_fb, n_bad = [], 0, 0
    for _ in range(steps):
        per, g, st = attack_grad(model, perturb, delta, y, amp, mask=mask)
        losses.append(per)
        n_fb += st == 1
        n_bad += st == 2
        delta = (delta + step_size * torch.sign(g)).clamp(-eps, eps)
    return perturb(delta).detach(), dict(losses=losses, n_fallback=n_fb, n_nonfinite=n_bad, delta=delta.detach())


class PGD:
    adversarial = True
    twin_mask = None      # class mask of the attack objective; None = all classes

    def __init__(self, norm, eps_uV=EPS_UV, steps=STEPS, step_frac=STEP_FRAC, amp=False, seed=0, device="cpu", tag=0):
        self.eps = eps_in_std(eps_uV, norm)
        self.steps, self.step_frac, self.amp = steps, step_frac, amp
        self.gen = device_generator(device, seed, 104, tag)
        self.n_fallback = self.n_nonfinite = 0

    def __call__(self, model, x, y, strength=1.0):
        eps = self.eps * strength
        if eps <= 0:
            return x
        with attack_mode(model):
            x2, info = pgd_attack(model, x, y, eps, self.steps, self.step_frac * eps / self.steps, gen=self.gen,
                                  amp=self.amp, mask=self.twin_mask)
        self.n_fallback += info["n_fallback"]
        self.n_nonfinite += info["n_nonfinite"]
        return x2
