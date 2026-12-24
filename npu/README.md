# All-FM piano on the NPU

The operators of ../fm (every carrier phase-modulated, matching the recordings), computed on the Intel NPU: carriers, modulators, FM,
levels and mix. 160 tiles x 256 carriers = 40,960 operators in stereo; the older ../fmpiano.py evaluates sines one by one and holds 1,536.

- A decaying sine over one block is a fixed table times its state at the block's start, so a tile is one matrix product
  `[256 samples, 2K] x [2K, 4]`. The CPU (../cpu/core/src/tiles.rs) writes a table at the strike or release, then 8 numbers per carrier and block.
- `[T, N, 2K] x [T, 4, 2K]^T` runs in under 1 ms; the transposed form of the same product takes 5 ms, and a Gather or a sum over the last axis 11 ms.
- The NPU sometimes answers about 4 ms late whatever the work. Two blocks are kept under way: 1.7 ms per block on average (about twice that while it stalls), budget 5.33 ms.
- One modulator per note (`python fm/fmfit.py --one` -> ../fm/fm_one.npz), so carriers can be sorted by decay and tiles free up early.
  With no tile free, the quietest one is given up.
- `python compare88.py --npufm` in the parent folder: all 88 keys against the recordings.
