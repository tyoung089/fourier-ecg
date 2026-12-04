"""Standard ECG augmentation baseline (--aug std).

In uV, per record, all three always applied (a fresh draw per sample per step):
  1. amplitude scaling, lead-shared:  x <- g x,  g ~ U(0.9, 1.1)
  2. additive white Gaussian noise:   + sigma n(t),  sigma ~ U(0, 50 uV) per lead, n ~ N(0, 1) iid
  3. baseline wander:                 + sum_{i=1,2} A_i sin(2 pi f_i t + phi_i) per lead,
                                       A_i ~ U(0, 100 uV), f_i ~ U(0.05, 0.5) Hz, phi_i ~ U(0, 2 pi)
Noise and wander are drawn for the 8 independent leads (I, II, V1-V6) and III, aVR, aVL, aVF are then
recomputed from I and II (ecgfp.spectral.leads.from_independent), so the output is a lead-consistent
12-lead ECG like every other method (noise and wander physically arise at the electrodes, so
they too obey Einthoven/Goldberger). Scaling is lead-shared and keeps the algebra by itself.

Ranges are OUR choices, kept conservative and physiological: +-10% gain is the IEC amplitude-accuracy
scale (5%) doubled; 50 uV RMS is a noisy but readable recording; 0.05-0.5 Hz covers respiration
(TaskAug, Raghu et al. CHIL 2022, uses 1/6-1/2 Hz for its baseline-wander op) and slow electrode drift;
<= 2 x 100 uV of wander keeps the augmentation mild (real wander can reach several hundred uV). For comparison,
TaskAug's ops at initialisation: scaling U(0.75, 1.25) x 0.5, noise 0.25 x sigmoid(s) x lead std, wander
amplitude 0.25 x sigmoid(s) x U(0, 1) (standardised units), all with learned strengths.

No time shift: the model (convolutions + global max/avg pooling) is close to shift-invariant already, and
a circular roll of a 10-s record joins its end to its start (a step and a broken beat in the window) while
a non-circular shift needs padding with invented samples.
"""
import math

import torch

from ecgfp.spectral.leads import INDEPENDENT, from_independent

from .base import FS, device_generator

SCALE = (0.9, 1.1)
NOISE_UV = (0.0, 50.0)
WANDER_UV = (0.0, 100.0)
WANDER_HZ = (0.05, 0.5)
N_SINUSOIDS = 2

CONFIG = dict(scale=list(SCALE), noise_sigma_uV=list(NOISE_UV), wander_amp_uV=list(WANDER_UV),
              wander_hz=list(WANDER_HZ), wander_n_sinusoids=N_SINUSOIDS, leads="independent8+derived",
              time_shift=False)


def _u(shape, gen, lo, hi, device):
    return lo + (hi - lo) * torch.rand(shape, generator=gen, device=gen.device).to(device)


def standard_aug_uv(x, gen, fs=FS):
    """x (B, 12, T) in uV -> augmented x (uV). gen: torch.Generator (any device)."""
    B, _, T = x.shape
    dev = x.device
    g = _u((B, 1, 1), gen, *SCALE, dev)
    xs = x * g
    xi = xs[:, list(INDEPENDENT)]
    sigma = _u((B, len(INDEPENDENT), 1), gen, *NOISE_UV, dev)
    noise = torch.randn((B, len(INDEPENDENT), T), generator=gen, device=gen.device).to(dev) * sigma
    amp = _u((B, len(INDEPENDENT), N_SINUSOIDS, 1), gen, *WANDER_UV, dev)
    freq = _u((B, len(INDEPENDENT), N_SINUSOIDS, 1), gen, *WANDER_HZ, dev)
    phase = _u((B, len(INDEPENDENT), N_SINUSOIDS, 1), gen, 0.0, 2 * math.pi, dev)
    t = torch.arange(T, device=dev, dtype=x.dtype) / fs
    wander = (amp * torch.sin(2 * math.pi * freq * t + phase)).sum(dim=2)
    return from_independent(xi + noise + wander)


class StandardAug:
    adversarial = False

    def __init__(self, norm, seed=0, device="cpu", tag=0):
        self.norm = norm
        self.gen = device_generator(device, seed, 102, tag)

    def __call__(self, model, x, y, strength=1.0):
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            return self.norm.from_uv(standard_aug_uv(self.norm.to_uv(x.float()), self.gen))
