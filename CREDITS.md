# Credits and licenses

## Salamander Grand Piano V3

- Title: Salamander Grand Piano V3 (Yamaha C5)
- Author: Alexander Holm
- Source: https://github.com/sfzinstruments/SalamanderGrandPiano (SFZ remapping by kinwie), original: https://archive.org/details/SalamanderGrandPianoV3
- License: Creative Commons Attribution 3.0 Unported (CC BY 3.0), https://creativecommons.org/licenses/by/3.0/

**In this repository** there are no recordings, only data measured from them. Changes: 120 recordings (30 notes, 4 of
the 16 velocity layers) were analysed and turned into numbers.

- `analysis.json`, `calib.json`: levels, tunings and envelopes of the partials
- `cpu/modes.npz`: each recording as a sum of damped oscillations
- `fm/fm.npz`, `fm/fm_one.npz`: each recording as a sum of frequency-modulated operators
- `vst/NPU Piano.vst3`: contains the data of `fm/fm_one.npz`

**The REAL mode** plays the recordings themselves. They are downloaded unchanged from the source above when REAL is
clicked; on playback they are trimmed to 8 seconds, resampled for the notes in between and scaled with the key strength.

The author of the recordings does not endorse this project.

## VST 3

The plug-in's interfaces are written after Steinberg's VST 3 SDK 3.8 (MIT License, Copyright (c) Steinberg Media
Technologies GmbH); none of its files are included. VST is a registered trademark of Steinberg Media Technologies GmbH.
