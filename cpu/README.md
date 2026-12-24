# CPU modal piano

Each note is a formula: a sum of damped oscillations, both microphones at once,

    left(t), right(t) = sum over modes k of  a_k * exp(-d_k t) * sin(2 pi f_k t + phase_k)

with 500-1900 modes per note, fitted to the recording so that *subtracting* the two leaves almost nothing.
Beating strings are simply modes a fraction of a Hz apart; the hammer strike is made of short-lived modes.
No samples are played back, and there is no modulation between operators: this is the additive end of FM.

- `..\play_cpu.bat` — play. Tab: CPU / REAL, Space: pedal, A: string resonance on/off
- `modal.py` — the decomposition (ESPRIT per band, long to short time scales, joint least squares)
- `fit_all.py` — all 30 notes x 4 velocity layers -> `modes.npz` (~11 min on 16 processes)
- `core/` — Rust synthesis core (AVX2, no dependencies): one complex multiplication per mode and sample
- `piano.py --bench` — speed;  `python ..\compare88.py --cpu [velocity]` — all 88 keys against REAL

Not reproduced on purpose: background noise and mains hum of the recording.
Voice data derived from the Salamander Grand Piano V3 by Alexander Holm, CC-BY 3.0.

## Window (`ui.py`, shared by the CPU, FM and NPU pianos)

Drag the blue (left hand, Z row) and red (right hand, Q row) bars to put each hand anywhere on the 88 keys, one white key at a time; the mouse wheel does the same. Each hand has its own strength slider. The keys can be played with the mouse (nearer the front edge = louder). Behind the rising notes is the spectrum of the output, lined up with the keys. Positions and strengths are kept in `ui_settings.json`.
