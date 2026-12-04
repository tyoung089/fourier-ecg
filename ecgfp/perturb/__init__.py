"""Training-time perturbations: random spectral families, baselines, attacks.

  base.py             units (standardised <-> uV), seeded generators, warm-up/ramp schedule, attack mode
                      (eval + frozen parameters), fp16-safe input gradients, aligned-RMS monitor
  random_aug.py       random smooth spectral families (phase, magnitude, both, minphase, perbin) via
                      ecgfp.spectral.families.sample + fourier.perturb (remove_shift=True)
  standard_aug.py     amplitude scaling, Gaussian noise, baseline wander
  pgd_time.py         L-inf PGD in the time domain (Madry et al. 2018)
  phaseat1d.py        PhaseAT-1D: 1-D port of PhaseAT (the authors' reference code phase_at.py) with listed fixes
  wavelet.py          adversarial analytic-band local-phase ("wavelet") twin: 8 bands, lead-shared time-varying
                      phase per band (B-spline knots one band cycle apart), budget slow 45 deg / 3-8 Hz 2 ms / >= 8 Hz 1 ms
  wavelet_controls.py controls of the wavelet twin: wavelet-rand (random box corners, no attack, the wavelet schedule)
                      and wavelet-mag (adversarial band-envelope gain on the same analysis and knots, |g_b| <= 0.9);
                      wavelet-mag-rand (wavelet-mag's box, random corners), wavelet-both (phase and gain knots attacked
                      together, one common multiple c) and wavelet-both-rand (its two boxes, random corners)
  methods.py          config dict <-> method objects (the one entry point used by ecgfp.train)

Every method maps a standardised batch x (B, 12, 5000) at 500 Hz to x' of the same shape. The training
objective is 0.5 BCE(model(x), y) + 0.5 BCE(model(x'), y) for every method.
"""
