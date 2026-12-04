"""Controls and counterparts of the wavelet twin. Internal names, kept because they appear in the hashed configuration
strings below: R3 = --aug wavelet --level 1 (adversarial phase in bands over time, wavelet.py), M = --aug wavelet-mag,
RM = --aug wavelet-mag-rand, AB = --aug wavelet-both, RB = --aug wavelet-both-rand. Each control differs from R3 in ONE
respect, on R3's own bands, analysis, knots and per-band bound (wavelet.py).

--aug wavelet-rand ("random vs adversarial wavelet phase"): R3's twin x' = wavelet.twin(x, theta), lead-shared,
no time mask, with theta DRAWN instead of attacked:
    theta_bk = s eps_b xi_bk,   xi_bk iid Rademacher (+-1), independent per record, knot and training step,
i.e. a uniformly random CORNER of R3's box |theta_bk| <= s eps_b (eps_b = wavelet.band_eps: bands < 3 Hz 45 deg, 3-8 Hz
2 ms, >= 8 Hz 1 ms of local shift at the band centre). No model call, no gradient.
Why corners and not U(-eps_b, eps_b): R3's attack ends with ~63% of its knots on the box face (R3 seed 0 train_log
fb_on_box_frac_mean 0.627 at full budget), so a corner is a twin at least as large as R3's in parameter terms. The control
errs on the side of "random is as strong as the attack": conservative for the claim "the adversary matters".
Draws: a CPU torch.Generator seeded with (run seed, RAND_TAG = 105, tag) (base.cpu_generator; tag 0 training, 1 trace;
101, 102, 104 are rand, std, pgd), so the draws do not depend on the device; theta is then moved to x's device.
Schedule: EXACTLY R3's (methods.strength): warm-up 5 epochs at strength 0, where train_step takes the plain ERM step,
then a 5-epoch linear ramp of s. The method is not an attack (adversarial = False: no model, no attack steps, so no
--attack-steps and no steps / step_frac / attack_mode in its config) but it is SCHEDULED (scheduled = True,
methods.SCHEDULED): its budget follows warm-up + ramp and strength 0 is the ERM step, as for every attack. So it differs
from R3 only in how theta is chosen.

--aug wavelet-mag ("wavelet magnitude vs wavelet phase"): the same analysis z_b and the same knots (PhaseField:
cubic B-splines one band-centre cycle apart, 1148 per record), but each band's envelope is SCALED instead of its phase
turned:
    x' = x + sum_b Re{z_b} g_b(t) = r + sum_b Re{z_b (1 + g_b(t))},   g_b(t) = sum_k theta_bk beta3((t - c_bk) / h_b)
(R3: r + sum_b Re{z_b e^(i phi_b(t))}). Box |theta_bk| <= gamma_b = min(s eps_b, GAIN_CAP), GAIN_CAP = 0.9: the B-splines
are >= 0 and sum to 1, so |g_b(t)| <= gamma_b <= 0.9 and 1 + g_b >= 0.1 (a band's gain never flips sign).
The per-band bound SHAPE is the phase twin's eps_b on purpose: for small angles |Re{z (e^(i phi) - 1)}| ~ |Im z| |phi|
and |Re{z} g| have the same size for |g| = |phi|, so the only change from R3 is the direction of the complex multiplier
(1 + g scales, e^(i phi) rotates). The cap binds where s eps_b > 0.9: first the slow bands (45 deg = 0.785 rad, s > 1.146),
then 35-60 Hz (0.288 rad, s > 3.13); the bands where it binds are recorded (first-batch diagnostics, strength matching).
Attack, as wavelet.wavelet_attack (K = 5; model in eval mode with frozen parameters, base.attack_mode; fp16-safe
gradients, base.attack_grad):
    theta_0 = 0 (no random start)
    repeat K times: g = dL/dtheta (the per-sample BCE)
                    theta <- clip(theta + eta_b sign(g), -gamma_b, gamma_b),   eta_b = 2.5 gamma_b / K
    feasibility: max |theta_bk| <= gamma_b exactly (float64; RuntimeError otherwise).
dL/dg_b(t) = sum_l gx_l(t) Re z_(l,b)(t) (gx = dL/dx'); autograd computes it (tested against a finite difference).
One g_b(t) for all leads: x' = x + sum_b g_b(t) Re z_(l,b)(t), and Re z_(l,b) is the same linear band filter on every lead,
so x' is the same linear operator on every lead: III = II - I etc. are kept.

Units (both): x is the standardised model input. The constant -mean/std of the standardisation is DC, which is in the
untouched residual, and every z_b of x_std is z_b(x_uV) / std: twin(x_std) = (twin(x_uV) - mean) / std (tested).
Precision: analysis and twin in fp32 with autocast disabled (wavelet.analyze / field_for); theta float64.
Cost: wavelet-rand = one analysis and one twin per batch (no attack passes); wavelet-mag = R3's (the same analysis and
field; per step a product instead of a sin / cos).

"Magnitude, phase and both" in bands over time: three more settings on R3's bands, analysis z_b, knots, lead-shared
fields, warm-up + ramp and loss, each the counterpart of a setting above.

--aug wavelet-mag-rand (RM, "random magnitude in bands"): wavelet-mag's twin x' = mag_twin(x, theta) with theta DRAWN in
wavelet-mag's box instead of attacked:
    theta_bk = gamma_b xi_bk,   gamma_b = min(s eps_b, GAIN_CAP) (gain_bound),   xi_bk iid Rademacher per record, knot and
                                training step,
a uniformly random corner of M's box at level s (the wave runs it at M's level MAG_RATIO = 0.669). No model call, no
gradient; scheduled exactly as wavelet-rand (strength 0 = the plain ERM step). It is to wavelet-mag what wavelet-rand is to
R3. Draws: CPU torch.Generator seeded with (run seed, MAG_RAND_TAG = 112, tag); tag 0 training, 1 trace.

--aug wavelet-both (AB, "adversarial magnitude + phase in bands"): each band is turned AND scaled,
    x' = r + sum_b Re{ z_b (1 + g_b(t)) e^(i phi_b(t)) } = x + sum_b Re{ z_b ((1 + g_b) e^(i phi_b) - 1) },
computed as R3's change (wavelet.change, the half-angle form) plus sum_b g_b Re{z_b e^(i phi_b)} = sum_b g_b (Re z_b cos phi_b
- Im z_b sin phi_b) (both_change): exactly 0 where phi_b = g_b = 0; with every gain knot 0 it is R3's twin, with every phase
knot 0 wavelet-mag's twin, in floating point (tested). Two knot sets of 1148 on R3's knots (PhaseField; phi_b = the phase
field of theta^phi, g_b = the same field of theta^g; 2296 knobs per record), one common multiple c = --level on both boxes:
    |theta^phi_bk| <= c eps_b                         (R3's box at level c)
    |theta^g_bk|   <= gamma_b = min(c MAG_RATIO eps_b, GAIN_CAP)   (M's box at level c MAG_RATIO: both_gain_bound)
MAG_RATIO = 0.669 is M's level, eval-loss matched to R3, so c = 1 would put
each box at its own setting's matched size and AB would be harder than either; c ("equal hardness") is set by eval-loss
matching to R3. The cap binds on the slow bands only for c > 1.713.
Attack: R3's / M's loop on both knot sets at once (theta = [theta^phi | theta^g], (B, 2296) float64): theta_0 = 0; K = 5
times g = dL/dtheta (autograd; the per-sample BCE), theta <- clip(theta + eta sign(g)),
eta = 2.5 x bound / K per band and knot set; model in eval mode with frozen parameters (base.attack_mode), fp16-safe
gradients (base.attack_grad); feasibility of both boxes checked in float64 (RuntimeError otherwise).
dL/dphi_b(t) = -sum_l gx_l(t) (1 + g_b(t)) Im{z_(l,b) e^(i phi_b)}, dL/dg_b(t) = sum_l gx_l(t) Re{z_(l,b) e^(i phi_b)}
(gx = dL/dx'); autograd computes both (tested against a finite difference). One phi_b and one g_b for all leads: the
same linear operator on every lead, so III = II - I etc. are kept.

--aug wavelet-both-rand (RB, "random magnitude + phase in bands"): AB's twin at a random corner of AB's two boxes at the same
level c, theta^phi_bk = c eps_b xi_bk and theta^g_bk = gamma_b xi'_bk with xi, xi' independent iid Rademacher (one draw
of 2296 signs per record and training step); no attack, scheduled as wavelet-rand. Draws: CPU torch.Generator seeded with
(run seed, BOTH_RAND_TAG = 113, tag).

Units, precision and lead algebra as above (the same analysis and fields). Cost: RM, RB as wavelet-rand (one analysis and
one twin per batch); AB as R3 plus a second field, a cos and the gain products per step.
"""
import torch

from . import wavelet as W
from .base import attack_grad, attack_mode, cpu_generator

GAIN_CAP = 0.9             # |g_b| <= 0.9: 1 + g_b >= 0.1
RAND_TAG = 105             # generator stream of wavelet-rand (random_aug 101, standard_aug 102, pgd 104)
MAG_RAND_TAG = 112         # wavelet-mag-rand
BOTH_RAND_TAG = 113        # wavelet-both-rand
# M's level: --aug wavelet-mag --level 0.669 (cfg 164a3392), eval-loss matched to R3. AB's gain box is M's at
# c x MAG_RATIO; RM runs at it
MAG_RATIO = 0.669
_ATTACK_KEYS = ("init", "direction", "step_rule", "projection")

# The configuration entries below are recorded in each run's configuration and hashed (cfg_hash), so their text is kept
# exactly as the runs were trained with (file names in it refer to the project's internal tools)

CONFIG_RAND = dict({k: v for k, v in W.CONFIG.items() if k not in _ATTACK_KEYS},
                   draw="theta_bk = s eps_b xi_bk, xi_bk iid Rademacher (+-1) per record, knot and training step: a "
                        "random corner of R3's box; no model call, no gradient",
                   draw_rationale="corners, not U(-eps_b, eps_b): R3's attack ends with ~63% of its knots on the box "
                                  "face (seed 0 fb_on_box_frac_mean 0.627), so a corner is a twin at least as large in "
                                  "parameter terms (conservative for 'the adversary matters')",
                   generator="CPU torch.Generator, seed (run seed, 105, tag); tag 0 training, 1 trace",
                   schedule="R3's: warm-up epochs = the ERM step, then a linear ramp of s (methods.strength)")
CONFIG_MAG = dict({k: v for k, v in W.CONFIG.items() if k not in ("twin", "phase_field", "budget", "step_rule")},
                  twin="x' = x + sum_b Re{z_b} g_b = r + sum_b Re{z_b (1 + g_b)}, g_b lead-shared (the phase twin's "
                       "e^(i phi_b) replaced by the real gain 1 + g_b)",
                  gain_field="g_b(t) = sum_k theta_bk beta3((t - c_bk) / h_b), the phase twin's knots (cubic B-splines "
                             "one band-centre cycle apart, 1148 knots / 10 s)",
                  budget=dict(phase_budget=W.CONFIG["budget"], gain_cap=GAIN_CAP,
                              rule="gamma_b = min(s eps_b, gain_cap), eps_b the phase twin's per-band bound (same "
                                   "shape: |Re z| g ~ |Im z| phi for small angles); box |theta_bk| <= gamma_b = exact "
                                   "bound on |g_b(t)|; 1 + g_b >= 0.1",
                              cap_binds="where s eps_b > gain_cap: the slow bands for s > 1.146, 35-60 Hz for s > 3.13"),
                  step_rule="eta_b = 2.5 gamma_b / K")
# RM = wavelet-mag's twin and box, drawn; AB = phase and gain knots attacked together; RB = AB drawn (module docstring)
CONFIG_MAG_RAND = dict({k: v for k, v in CONFIG_MAG.items() if k not in _ATTACK_KEYS},
                       draw="theta_bk = gamma_b xi_bk, gamma_b = min(s eps_b, gain_cap), xi_bk iid Rademacher (+-1) per "
                            "record, knot and training step: a random corner of wavelet-mag's box; no model call, no "
                            "gradient",
                       draw_rationale="corners, as wavelet-rand: RM is to wavelet-mag what wavelet-rand is to R3",
                       generator=f"CPU torch.Generator, seed (run seed, {MAG_RAND_TAG}, tag); tag 0 training, 1 trace",
                       schedule="R3's: warm-up epochs = the ERM step, then a linear ramp of s (methods.strength)")
CONFIG_BOTH = dict({k: v for k, v in W.CONFIG.items() if k not in ("twin", "budget", "step_rule")},
                   twin="x' = x + sum_b Re{z_b ((1 + g_b) exp(i phi_b) - 1)} = r + sum_b Re{z_b (1 + g_b) exp(i phi_b)}, "
                        "phi_b and g_b lead-shared; computed as R3's change + sum_b g_b Re{z_b exp(i phi_b)}",
                   gain_field=CONFIG_MAG["gain_field"],
                   knot_sets="two on R3's knots: theta = [phase knots | gain knots], 1148 + 1148 = 2296 per record",
                   budget=dict(level="c, one common multiple on both boxes",
                               phase=dict(W.CONFIG["budget"], box="|theta^phi_bk| <= c eps_b (R3's box at level c)"),
                               gain=dict(mag_ratio=MAG_RATIO, gain_cap=GAIN_CAP,
                                         mag_ratio_source="wavelet-mag's level, eval-loss matched to R3 (strength_match.json "
                                                          "arms ctl-wmag)",
                                         box="|theta^g_bk| <= gamma_b = min(c mag_ratio eps_b, gain_cap) (wavelet-mag's "
                                             "box at level c mag_ratio)"),
                               rule="c set by eval-loss matching to R3 (tools/strength_match.py --arm both)"),
                   attack="both knot sets at once: one gradient of the twin loss per step, a sign step on every knot",
                   step_rule="eta = 2.5 x bound / K per band and knot set (eps: c eps_b, gain: gamma_b)")
CONFIG_BOTH_RAND = dict({k: v for k, v in CONFIG_BOTH.items() if k not in _ATTACK_KEYS + ("attack",)},
                        draw="theta^phi_bk = c eps_b xi_bk, theta^g_bk = gamma_b xi'_bk, xi and xi' independent iid "
                             "Rademacher (+-1) per record, knot and training step: a random corner of wavelet-both's two "
                             "boxes; no model call, no gradient",
                        draw_rationale="corners, as wavelet-rand: RB is to wavelet-both what wavelet-rand is to R3",
                        generator=f"CPU torch.Generator, seed (run seed, {BOTH_RAND_TAG}, tag); tag 0 training, 1 trace",
                        schedule="R3's: warm-up epochs = the ERM step, then a linear ramp of c (methods.strength)")


def gain_bound(scale, cap=GAIN_CAP):
    """(nb,) float64: the per-band gain bound gamma_b = min(s eps_b, cap) at level s = scale."""
    return W.band_eps(scale).clamp(max=cap)


def mag_change(zr, g):
    """x' - x = sum_b Re z_b g_b, (B, L, T); g (B, nb, T) lead-shared."""
    return (zr * g[:, None]).sum(dim=-2)


def mag_twin(x, theta, z=None):
    """x' (x's working dtype) for gain knots theta (B, K) any float dtype (differentiable); z = wavelet.analyze(x) if
    given."""
    zr, _ = W.analyze(x) if z is None else z
    with torch.autocast(x.device.type, enabled=False):
        xw = x.to(zr.dtype)
        return xw + mag_change(zr, W.field_for(x.shape[-1], x.device, zr.dtype)(theta))


def mag_attack(model, x, y, scale, steps=W.STEPS, step_frac=W.STEP_FRAC, amp=False, mask=None, record=False):
    """-> (x', info). The model must already be in attack mode (base.attack_mode). scale > 0.
    info: per-step losses (before each step), fp32 fallbacks, theta (B, K) float64, gamma_b (nb,), cap_binds (nb,) bool
    (s eps_b > GAIN_CAP), on_box_frac (B,) (share of knots with |theta| = gamma_b), and with record=True theta after
    every step. mask: the class mask of the attack objective (None = all classes)."""
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    z = W.analyze(x)
    fld = W.field_for(x.shape[-1], x.device, z[0].dtype)
    gamma_b = gain_bound(scale).to(x.device)
    gam = fld.knot_eps(gamma_b)
    eta = step_frac * gam / steps
    theta = torch.zeros(x.shape[0], sum(fld.K), dtype=W.COEF_DTYPE, device=x.device)
    losses, thetas, n_fb, n_bad = [], [], 0, 0
    for _ in range(steps):
        per, g, st = attack_grad(model, lambda th: mag_twin(x, th, z), theta, y, amp, mask=mask)
        losses.append(per)
        n_fb += st == 1
        n_bad += st == 2
        theta = W.project(theta + eta * torch.sign(g).to(W.COEF_DTYPE), gam)
        if record:
            thetas.append(theta.clone())
    if not bool((theta.abs() <= gam).all()):
        raise RuntimeError(f"wavelet-mag: infeasible twin, max |theta| / gamma {float((theta.abs() / gam).max()):.9g}")
    with torch.no_grad():
        x2 = mag_twin(x, theta, z)
    info = dict(losses=losses, n_fallback=n_fb, n_nonfinite=n_bad, theta=theta, gamma_b=gamma_b,
                cap_binds=W.band_eps(scale) > GAIN_CAP, on_box_frac=(theta.abs() == gam).to(W.COEF_DTYPE).mean(dim=-1))
    if record:
        info["thetas"] = thetas
    return x2.detach(), info


def both_gain_bound(scale, cap=GAIN_CAP):
    """(nb,) float64: wavelet-both's per-band gain bound gamma_b = min(c MAG_RATIO eps_b, cap) at level c = scale, i.e.
    wavelet-mag's gain_bound at level c MAG_RATIO."""
    return gain_bound(scale * MAG_RATIO, cap)


def both_knot_bound(fld, scale):
    """-> (eps_b, gamma_b, bound): wavelet-both's per-band phase bound c eps_b and gain bound gamma_b (nb,) float64 at level
    c = scale, and the per-knot bound (2K,) of theta = [phase knots | gain knots] (on eps_b's device)."""
    eps_b, gamma_b = W.band_eps(scale), both_gain_bound(scale)
    return eps_b, gamma_b, torch.cat([fld.knot_eps(eps_b), fld.knot_eps(gamma_b)])


def both_change(zr, zi, phi, g):
    """x' - x = sum_b Re{z_b ((1 + g_b) e^(i phi_b) - 1)} = R3's change (wavelet.change, half-angle form) + sum_b g_b
    (Re z_b cos phi_b - Im z_b sin phi_b), (B, L, T); phi, g (B, nb, T) lead-shared. Exactly 0 where phi = g = 0; R3's
    change where g = 0 and mag_change where phi = 0, in floating point."""
    c, s = torch.cos(phi)[:, None], torch.sin(phi)[:, None]
    return W.change(zr, zi, phi) + ((zr * c - zi * s) * g[:, None]).sum(dim=-2)


def both_twin(x, theta_phase, theta_gain, z=None):
    """x' (x's working dtype) for phase knots theta_phase and gain knots theta_gain, each (B, K) any float dtype
    (differentiable); z = wavelet.analyze(x) if given."""
    zr, zi = W.analyze(x) if z is None else z
    with torch.autocast(x.device.type, enabled=False):
        xw = x.to(zr.dtype)
        fld = W.field_for(x.shape[-1], x.device, zr.dtype)
        return xw + both_change(zr, zi, fld(theta_phase), fld(theta_gain))


def both_attack(model, x, y, scale, steps=W.STEPS, step_frac=W.STEP_FRAC, amp=False, mask=None, record=False):
    """-> (x', info). The model must already be in attack mode (base.attack_mode). scale = c > 0. The two knot sets are one
    attack variable theta = [phase knots | gain knots] (B, 2K) float64, attacked together (module docstring).
    info: per-step losses (before each step), fp32 fallbacks, theta_phase and theta_gain (B, K) float64, eps_b and gamma_b
    (nb,), cap_binds (nb,) bool (c MAG_RATIO eps_b > GAIN_CAP), on_box_frac (B,) (share of all 2K knots on their box
    face), on_box_frac_phase / on_box_frac_gain (B,) (per knot set), and with record=True theta (B, 2K) after every step.
    mask: the class mask of the attack objective (None = all classes)."""
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    z = W.analyze(x)
    fld = W.field_for(x.shape[-1], x.device, z[0].dtype)
    K = sum(fld.K)
    eps_b, gamma_b, bound = (v.to(x.device) for v in both_knot_bound(fld, scale))
    eta = step_frac * bound / steps
    theta = torch.zeros(x.shape[0], 2 * K, dtype=W.COEF_DTYPE, device=x.device)
    losses, thetas, n_fb, n_bad = [], [], 0, 0
    for _ in range(steps):
        per, g, st = attack_grad(model, lambda th: both_twin(x, th[:, :K], th[:, K:], z), theta, y, amp, mask=mask)
        losses.append(per)
        n_fb += st == 1
        n_bad += st == 2
        theta = W.project(theta + eta * torch.sign(g).to(W.COEF_DTYPE), bound)
        if record:
            thetas.append(theta.clone())
    if not bool((theta.abs() <= bound).all()):
        raise RuntimeError(f"wavelet-both: infeasible twin, max |theta| / bound {float((theta.abs() / bound).max()):.9g}")
    with torch.no_grad():
        x2 = both_twin(x, theta[:, :K], theta[:, K:], z)
    on = (theta.abs() == bound).to(W.COEF_DTYPE)
    info = dict(losses=losses, n_fallback=n_fb, n_nonfinite=n_bad, theta_phase=theta[:, :K], theta_gain=theta[:, K:],
                eps_b=eps_b, gamma_b=gamma_b, cap_binds=W.band_eps(scale * MAG_RATIO) > GAIN_CAP,
                on_box_frac=on.mean(dim=-1), on_box_frac_phase=on[:, :K].mean(dim=-1),
                on_box_frac_gain=on[:, K:].mean(dim=-1))
    if record:
        info["thetas"] = thetas
    return x2.detach(), info


class WaveletRand:
    adversarial = False   # no model call, no attack steps
    scheduled = True      # R3's warm-up + ramp (methods.SCHEDULED): at strength 0 train_step takes the ERM step

    def __init__(self, scale=W.SCALE, seed=0, tag=0):
        self.scale = float(scale)
        self.gen = cpu_generator(seed, RAND_TAG, tag)
        self.last = None

    def draw(self, n, eps):
        """(n, K) float64 on the CPU: theta_k = eps_k xi_k, xi iid +-1 from the method's generator; eps (K,) the per-knot
        bound (PhaseField.knot_eps of s eps_b)."""
        xi = 2 * torch.randint(0, 2, (n, len(eps)), generator=self.gen) - 1
        return eps * xi.to(W.COEF_DTYPE)

    def __call__(self, model, x, y, strength=1.0):
        s = self.scale * strength
        if s <= 0:
            return x
        eps = W.field_for(x.shape[-1], x.device).knot_eps(W.band_eps(s))       # (K,) float64 on the CPU
        theta = self.draw(x.shape[0], eps).to(x.device)
        with torch.no_grad():
            x2 = W.twin(x, theta)
        self.last = dict(theta=theta, on_box_frac=(theta.abs() == eps.to(x.device)).to(W.COEF_DTYPE).mean(dim=-1),
                         level_scale=torch.full((x.shape[0],), s, dtype=W.COEF_DTYPE, device=x.device))
        return x2.detach()

    def first_batch_extra(self):
        """First-batch diagnostics (methods.train_step): share of knots on the box face (1 by construction), level s."""
        return dict(fb_on_box_frac_mean=float(self.last["on_box_frac"].mean()),
                    fb_level_scale=float(self.last["level_scale"][0]))


class WaveletMag:
    adversarial = True
    twin_mask = None      # class mask of the attack objective; None = all classes

    def __init__(self, scale=W.SCALE, steps=W.STEPS, step_frac=W.STEP_FRAC, amp=False):
        self.scale, self.steps, self.step_frac, self.amp = float(scale), steps, step_frac, amp
        self.n_fallback = self.n_nonfinite = 0
        self.last = self.bands = None

    def __call__(self, model, x, y, strength=1.0):
        s = self.scale * strength
        if s <= 0:
            return x
        with attack_mode(model):
            x2, info = mag_attack(model, x, y, s, self.steps, self.step_frac, amp=self.amp, mask=self.twin_mask)
        self.n_fallback += info["n_fallback"]
        self.n_nonfinite += info["n_nonfinite"]
        self.last = dict(theta=info["theta"], on_box_frac=info["on_box_frac"],
                         level_scale=torch.full_like(info["on_box_frac"], s))
        self.bands = dict(gamma_b=info["gamma_b"], cap_binds=info["cap_binds"])
        return x2

    def first_batch_extra(self):
        """First-batch diagnostics (methods.train_step): share of knots on the box face, level s, the per-band gain bound
        gamma_b and the bands where the cap binds (s eps_b > GAIN_CAP)."""
        return dict(fb_on_box_frac_mean=float(self.last["on_box_frac"].mean()),
                    fb_level_scale=float(self.last["level_scale"][0]),
                    fb_gain_bound=[float(v) for v in self.bands["gamma_b"]],
                    fb_gain_cap_binds=[int(b) for b in torch.nonzero(self.bands["cap_binds"]).flatten()])


def _gain_extra(bands):
    """First-batch diagnostics of a gain box: the per-band gain bound gamma_b and the bands where the cap binds."""
    return dict(fb_gain_bound=[float(v) for v in bands["gamma_b"]],
                fb_gain_cap_binds=[int(b) for b in torch.nonzero(bands["cap_binds"]).flatten()])


class WaveletMagRand(WaveletRand):
    """--aug wavelet-mag-rand (RM, module docstring): wavelet-mag's twin at a random corner of wavelet-mag's box (theta_bk =
    +-gamma_b, gamma_b = min(s eps_b, GAIN_CAP)); wavelet-rand's draw, schedule and flags (adversarial False, scheduled
    True)."""

    def __init__(self, scale=W.SCALE, seed=0, tag=0):
        self.scale = float(scale)
        self.gen = cpu_generator(seed, MAG_RAND_TAG, tag)
        self.last = self.bands = None

    def __call__(self, model, x, y, strength=1.0):
        s = self.scale * strength
        if s <= 0:
            return x
        gamma_b = gain_bound(s)
        eps = W.field_for(x.shape[-1], x.device).knot_eps(gamma_b)        # (K,) float64 on the CPU
        theta = self.draw(x.shape[0], eps).to(x.device)
        with torch.no_grad():
            x2 = mag_twin(x, theta)
        self.last = dict(theta=theta, on_box_frac=(theta.abs() == eps.to(x.device)).to(W.COEF_DTYPE).mean(dim=-1),
                         level_scale=torch.full((x.shape[0],), s, dtype=W.COEF_DTYPE, device=x.device))
        self.bands = dict(gamma_b=gamma_b, cap_binds=W.band_eps(s) > GAIN_CAP)
        return x2.detach()

    def first_batch_extra(self):
        """First-batch diagnostics: share of knots on the box face (1), level s, the gain bound and where the cap binds."""
        return dict(super().first_batch_extra(), **_gain_extra(self.bands))


class WaveletBoth:
    adversarial = True
    twin_mask = None      # class mask of the attack objective; None = all classes

    def __init__(self, scale=W.SCALE, steps=W.STEPS, step_frac=W.STEP_FRAC, amp=False):
        self.scale, self.steps, self.step_frac, self.amp = float(scale), steps, step_frac, amp
        self.n_fallback = self.n_nonfinite = 0
        self.last = self.bands = None

    def __call__(self, model, x, y, strength=1.0):
        c = self.scale * strength
        if c <= 0:
            return x
        with attack_mode(model):
            x2, info = both_attack(model, x, y, c, self.steps, self.step_frac, amp=self.amp, mask=self.twin_mask)
        self.n_fallback += info["n_fallback"]
        self.n_nonfinite += info["n_nonfinite"]
        self.last = {k: info[k] for k in ("theta_phase", "theta_gain", "on_box_frac", "on_box_frac_phase",
                                          "on_box_frac_gain")}
        self.last["level_scale"] = torch.full_like(info["on_box_frac"], c)
        self.bands = dict(eps_b=info["eps_b"], gamma_b=info["gamma_b"], cap_binds=info["cap_binds"])
        return x2

    def first_batch_extra(self):
        """First-batch diagnostics: share of knots on the box face (all, phase, gain), level c, the gain bound and where the
        cap binds."""
        return dict(fb_on_box_frac_mean=float(self.last["on_box_frac"].mean()),
                    fb_on_box_frac_phase_mean=float(self.last["on_box_frac_phase"].mean()),
                    fb_on_box_frac_gain_mean=float(self.last["on_box_frac_gain"].mean()),
                    fb_level_scale=float(self.last["level_scale"][0]), **_gain_extra(self.bands))


class WaveletBothRand(WaveletRand):
    """--aug wavelet-both-rand (RB, module docstring): wavelet-both's twin at a random corner of its two boxes at level c
    (independent +-1 for every phase and gain knot, one draw of 2K signs); wavelet-rand's schedule and flags."""

    def __init__(self, scale=W.SCALE, seed=0, tag=0):
        self.scale = float(scale)
        self.gen = cpu_generator(seed, BOTH_RAND_TAG, tag)
        self.last = self.bands = None

    def __call__(self, model, x, y, strength=1.0):
        c = self.scale * strength
        if c <= 0:
            return x
        fld = W.field_for(x.shape[-1], x.device)
        K = sum(fld.K)
        eps_b, gamma_b, bound = both_knot_bound(fld, c)                    # (2K,) float64 on the CPU
        theta = self.draw(x.shape[0], bound).to(x.device)
        with torch.no_grad():
            x2 = both_twin(x, theta[:, :K], theta[:, K:])
        self.last = dict(theta_phase=theta[:, :K], theta_gain=theta[:, K:],
                         on_box_frac=(theta.abs() == bound.to(x.device)).to(W.COEF_DTYPE).mean(dim=-1),
                         level_scale=torch.full((x.shape[0],), c, dtype=W.COEF_DTYPE, device=x.device))
        self.bands = dict(eps_b=eps_b, gamma_b=gamma_b, cap_binds=W.band_eps(c * MAG_RATIO) > GAIN_CAP)
        return x2.detach()

    def first_batch_extra(self):
        """First-batch diagnostics: share of knots on the box face (1), level c, the gain bound and where the cap binds."""
        return dict(super().first_batch_extra(), **_gain_extra(self.bands))
