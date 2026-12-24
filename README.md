# NPU FM Piano

![The piano window: 88 keys with the QWERTY letters of each hand, notes rising from the keys, and the spectrum of the sound behind them](docs/screenshot.png)

A piano you play on the computer keyboard. Its sound is computed live by about 2,400 FM operators per note on the Intel
NPU, fitted to recordings of a Yamaha C5. Each hand's place on the 88 keys is dragged with the mouse.

## Install (Windows, one line)
In PowerShell:

```powershell
irm https://raw.githubusercontent.com/ryugyosoft-max/npu-fm-piano/main/install.ps1 | iex
```

It needs no administrator rights and no Python. Everything goes into `%LOCALAPPDATA%\npu-fm-piano`, with an "NPU PIANO"
shortcut on the desktop and in the Start menu, and the VST3 plug-in into `%LOCALAPPDATA%\Programs\Common\VST3`. Without
an Intel NPU the same FM piano runs on the CPU. Run the line again to update. To uninstall, delete that folder, the two
shortcuts and `NPU Piano.vst3`.

## In music software (VST3)
After the installation, rescan the plug-ins; the instrument is called **NPU Piano**. If your software does not look in the
folder above, copy `NPU Piano.vst3` from there to `C:\Program Files\Common Files\VST3`.

- It computes on the NPU, up to 48 kHz. Above that, or without an NPU, it computes the same FM on the CPU.
- The **Engine** parameter chooses NPU (640 samples of latency, reported to the host) or CPU (32 samples).
- Other parameters: FM Depth, String Resonance, Volume, Sustain Pedal (also MIDI CC 64). There is no window of its own:
  the host shows them.
- On the NPU, notes start on a grid of 256 samples (at most 2.7 ms early or late at 48 kHz); on the CPU, 64 samples.
- Two instances on the NPU kept up on a Core Ultra 9 285HX; with more, set some of them to CPU.
- Tested with a host made for the purpose and with JUCE's (through pedalboard), not yet in a full DAW.

## Played by an AI (MCP)
`mcp_server.py` is a [Model Context Protocol](https://modelcontextprotocol.io) server: an AI client can play the piano in
its window (the keys it presses are green), stop, change the sound, and save a score as a WAV file. For Claude Code, in
PowerShell:

```powershell
claude mcp add --scope user npu-piano -- "$env:LOCALAPPDATA\npu-fm-piano\venv\Scripts\python.exe" "$env:LOCALAPPDATA\npu-fm-piano\mcp_server.py"
```

For clients with a JSON file (Claude Desktop: `claude_desktop_config.json`), with your user name in the paths:

```json
{"mcpServers": {"npu-piano": {
  "command": "C:\\Users\\YOU\\AppData\\Local\\npu-fm-piano\\venv\\Scripts\\python.exe",
  "args": ["C:\\Users\\YOU\\AppData\\Local\\npu-fm-piano\\mcp_server.py"]}}}
```

Then ask, for example, "play a slow waltz on the piano". Tools: `play_notes`, `stop`, `set_sound`, `status`, `save_wav`.
It works over stdin / stdout and a named pipe of your own user; no network port is opened.

## The synths
Three share the window above and the REAL mode (the recorded piano):

- `play_npu.bat` — **all FM on the NPU**: about 2,400 modulated operators per note, 40,960 in all. See `npu/README.md`.
- `play_fm.bat` — the same all-FM idea on the CPU. See `fm/README.md`.
- `play_cpu.bat` — sums of damped oscillations fitted to the recordings, no FM. See `cpu/README.md`.

`explain/index.html` explains how it works with elementary-school arithmetic (Japanese).

## Setup
Windows, x64 with AVX2. By hand: `python -m venv venv`, `venv\Scripts\pip install -r requirements.txt`, then a `.bat` below.
`cpu/core/bin/pianocore.dll` is the built Rust core; `cargo build --release` in `cpu/core` makes your own, which is then
used instead. `python vst/build.py` builds the plug-in. The recordings `{C,D#,F#,A}{0-8}v{4,8,12,16}.flac` belong in `samples/salamander/` (not in the repository;
the newer versions fetch the 120 files themselves, 186 MB, when REAL is clicked).

## Credits
Piano sound: **Salamander Grand Piano V3** (Yamaha C5) by **Alexander Holm**, licensed under
[Creative Commons Attribution 3.0 Unported (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0/).
Source: [sfzinstruments/SalamanderGrandPiano](https://github.com/sfzinstruments/SalamanderGrandPiano), originally
[archive.org](https://archive.org/details/SalamanderGrandPianoV3). Which files here are derived from it, and what was
changed, is listed in [CREDITS.md](CREDITS.md). The author does not endorse this project.

VST is a registered trademark of Steinberg Media Technologies GmbH.

## First version
The first one, on the Intel NPU (Core Ultra 9 285HX, OpenVINO, fp16), played from a QWERTY keyboard.

- `play.bat` — play.  Z..M = lower octave, Q..U = upper octave, ←→ octave, ↑↓ velocity, Space = sustain,
  **Tab = swap FM / REAL (the recorded piano)**, Esc = quit
- `python fmpiano.py --demo [--device CPU]` — offline demo WAV
- `python analyze.py` — measure the piano samples → `analysis.json`; then `python calibrate.py` → `calib.json`
- `python compare88.py` — all 88 keys, REAL vs NPU → `compare88_wave.png`, `compare88_err.png`, `compare88.csv`
- `python compare.py` — listening A/B → `compare.wav`, `compare.png`
- `python band_view.py C2 [lo hi] [velocity]` — one key, one frequency band: spectrogram, waveform, level
- `fmpiano_v1.py` — first version (hand-written formulas, no measured data)

### Structure
16 voices x (40 sine operators per stereo channel + 8 two-operator FM pairs) = 1,536 operators; one NPU
inference per 256-sample block (~4.1 ms, ~4.7 ms with the CPU part, of a 5.33 ms budget).
Every partial has its own level, strike phase and envelope per microphone, measured from the recording.
Phases, envelopes and voice allocation run on the CPU.

## License
Code: [MIT](LICENSE). The data measured from the piano recordings (`analysis.json`, `calib.json`, `*.npz`) comes from a
CC BY 3.0 work: keep the attribution in [CREDITS.md](CREDITS.md) when you pass it on.
