"""Spectral perturbation toolbox: smooth phase / magnitude filters on 12-lead ECG.

  basis.py       cubic B-splines in ln f (K = 16, 0.67-150 Hz), basis matrix and d/df, d^2/df^2
  fourier.py     the operator: reflect-pad 2 s -> rfft -> H = exp(a + i delta) -> irfft -> crop; perturb()
  shift.py       W-weighted least-squares best delay tau* and its removal
  groupdelay.py  group delay, dispersion around tau*, ms <-> rad bridge
  families.py    random families (phase, magnitude, both, minimum phase, per bin)
  leads.py       lead algebra, per-lead modes
  diagnostics.py impulse responses, locality, pad leakage, causality, (aligned) relative RMS
"""
