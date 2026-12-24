# All-FM piano

Every operator is phase-modulated: `|A| e^(-d t) sin(w t + phi + I sin(m t))`, I = 1 rad (41 % of its power is in sidebands).
There is no plain sine and no sample playback. Carriers share one modulator per frequency group (13-18 per note), m near 65 Hz.

How it can match a recording: the carriers alone are made to equal `x(t) e^(-i I sin(m t))`. Modulating them gives x back, and
because the factor has magnitude 1 an error stays as small as it was. Sidebands that are not wanted cancel between operators.
This is wasteful on purpose: about 2 to 3 times the operators of the additive version (../cpu) for the same sound.

- `fmfit.py`: ../cpu/modes.npz -> fm.npz (120 notes, about 5 min, log in fit.log)
- `piano.py`: window and `--bench`; the audio code is ../cpu/core. A shared modulator is applied once, to the complex sum of its
  carriers, which is mathematically the same as modulating each one.
- `python compare88.py --fm` in the parent folder: all 88 keys against the recordings.

The error is held to the loudness of each time span (`SEG` in fmfit.py), not to the whole note: otherwise sidebands that are not quite
cancelled stay behind as a comb of tones every 65 Hz, heard as a mechanical rattle in the sustain from about D5 up (../npu/sustain_zoom_fixed.png).
