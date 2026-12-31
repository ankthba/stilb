# stilb

> Lossless compression of raw photographs near the photon-noise floor: the program (Rust, no
> dependencies), its two trained networks, and the data behind the paper.

**Paper:** [aniketh.net/research/stilb](https://aniketh.net/research/stilb/)
([PDF](https://aniketh.net/research/stilb.pdf)). Preprint, December 2026, not peer reviewed.

Most of a losslessly compressed raw photograph is sensor noise, which no lossless coder can
remove. Stilb goes after the rest. It predicts every sample with four least-squares predictors,
refitted every four samples, and with a small neural network that goes on learning from the photo
being packed. It measures which levels the camera's digital gain has made rare. Recent Fujifilm
bodies fill in their autofocus pixels from the pixels around them and, in some modes, also multiply
red and blue samples by a gain map. Stilb finds this arithmetic in the file and undoes it before
coding. Unpacking does it again and gives back every sample exactly.

It is built to make files small, not to be fast. On two cores of a laptop with an Apple M5 Pro, a Bayer
photo takes about 13 seconds per megapixel to pack, so five minutes for 24 megapixels, and about as
long to unpack. An X-Trans photo takes 12 to 16 seconds per megapixel to pack and 11 to 13 to unpack.
The name is an old unit of brightness.

## Results

One photo from each of 35 cameras, 888 megapixels in all. The cameras were set aside before the
first network was trained, and the program was frozen before the photos were downloaded. Four of
the cameras are in the training set under another name.

| Compared with | Photos | Stilb's files are smaller by (mean) | Median | Least to most | Smaller on |
|---|---|---|---|---|---|
| FLZ 2.2 | 35 | 4.8% | 2.5% | 0.4 to 31.0% | 35 of 35 |
| JPEG XL 0.11.2, slow settings chosen for raw files | 35 | 7.6% | 7.0% | 1.3 to 18.3% | 35 of 35 |
| RAWIC | 31 | 9.8% | 3.5% | 1.0 to 37.4% | 31 of 31 |
| Vector prediction (2006 method, own implementation) | 31 | 4.7% | 3.9% | 1.4 to 10.8% | 31 of 31 |

- [FLZ](https://github.com/kznsq/flz) and [RAWIC](https://arxiv.org/abs/2603.28105) are compressors made for
  raw photos, and both use neural networks. JPEG XL is a general image format.
- RAWIC and vector prediction were run on Bayer photos only. For these two the table counts only the compressed
  data, without the overhead of a file, which favours them slightly.
- Which rival is best differs from photo to photo. Against the smallest rival file of each photo, Stilb's files
  are 3.1% smaller on average (median 2.1%, from 0.4 to 8.9%).
- The table is about size, not speed. FLZ in its normal mode, using all cores, was about 380 times faster than
  Stilb. For 29 of the 35 photos the table counts a slower mode of FLZ, whose files are up to 0.3% smaller.
  JPEG XL at these settings took 25 seconds per megapixel to pack and 0.04 to unpack, on one core.
- Five photos whose cameras left gaps in the levels raise the mean against FLZ. The median describes
  an ordinary photo better. On the 25 photos that the camera had stored without any loss, the means
  are 2.7% against FLZ and 7.5% against JPEG XL.
- 16 of the photos were already compressed without loss by the camera. Stilb's files are 19.8%
  smaller than that data on average.
- None of the 35 photos has a Fujifilm gain map. On development crops from four cameras that use one,
  undoing the arithmetic saves 12.9% on average.
- Newer versions exist. FLZ 2.3 gave the same sizes on the five test photos on which it was tried, and
  JPEG XL 0.13.0 made files 2 to 3% larger on four tuning crops.
- cr3pack, MaiRaw, licmt and EMMA were not run, so this says nothing about them.
- 32 of the 35 packed photos have been unpacked and compared with the original sample by sample. All
  are identical. One more passed the checksum in its file. Two are still open, because the public
  archive of the photos went offline.

## What it stores

Stilb stores the sensor data, sample for sample, for Bayer, X-Trans and monochrome sensors. It does
**not** store the rest of a raw file, such as settings, lens data and previews. Keep your RAF, CR3,
NEF or ARW files: a packed file cannot replace them.

If the camera has already compressed a photo with loss, the packed file can be larger than the camera's own
file. This happened with two of the 35 test photos.

## Build and use

You need [Rust](https://rustup.rs). The two networks are built into the program. So far Stilb has only been
used on a Mac with an Apple chip. Linux should work the same way. On Windows, use WSL.

```bash
cargo build --release
```

On Intel and AMD this makes a program that needs the FMA and AVX2 instructions, which most such processors
made since about 2015 have. The speed there has not been measured.

With [LibRaw](https://www.libraw.org) and `pkg-config` installed, this packs a photo, unpacks it again,
compares every sample and prints the sizes. (On a Mac with Homebrew: `brew install libraw pkgconf`. On Debian
or Ubuntu: `sudo apt install g++ libraw-dev pkg-config`.)

```bash
./try.sh photo.RAF
```

The percentage it prints compares with the whole camera file, which also holds previews and settings.

The program itself does not read camera files. It works on 16-bit PGM files with one extra comment line for the
colour pattern of the sensor, for example `# cfa 2 0112` for Bayer RGGB (period, then the colour of each place:
0 red, 1 green, 2 blue). `extract/extract.cpp` makes such a file from the raw files of most cameras.

```bash
c++ -std=c++17 -O2 extract/extract.cpp -o extract/extract $(pkg-config --cflags libraw) $(pkg-config --libs-only-L --libs-only-l libraw)
```

```bash
extract/extract photo.RAF photo.pgm
```

```bash
target/release/rawcodec pack photo.pgm photo.stilb
```

```bash
target/release/rawcodec unpack photo.stilb back.pgm
```

The last command writes a PGM file with the bare sensor values, not a RAF file again.

The program file is still called `rawcodec`, its working name, because the tested version is frozen. It uses
about two cores. An X-Trans photo needs about 1.2 GB of memory at 16 megapixels, 1.6 GB at 27 and 2.4 GB at 41,
a Bayer photo about 0.6 GB at 12 megapixels and 1.1 GB at 24.

## Check the claims

The table above, from the size of every file:

```bash
python3 results/summary.py
```

Eight random scenes whose information content is known exactly. The script makes them, packs them and prints
how far the files end above that limit, which is 0.012 to 0.020 bits per sample. It takes about a minute and
needs numpy. The sizes should agree with [`results/scenes.csv`](results/scenes.csv) to the byte.

```bash
python3 theory/scenes.py scenes target/release/rawcodec
```

These scenes suit Stilb, because the best predictor for them is linear. They do not show that it comes as close
on photographs, where nobody knows the limit. On eight photos that were made four times smaller in each
direction and given known noise, its files end 0.40 bits per sample above the entropy of the noise on average
(0.23 to 0.61), those of FLZ 0.60 and those of JPEG XL 0.94. Part of that is the scene itself, which every coder
has to store. The numbers are in [`results/known_noise.csv`](results/known_noise.csv).

The formulas of the paper, checked numerically in a few seconds. This needs numpy too:

```bash
python3 theory/check.py
```

Repeating the test itself takes hours. [`results/test_photos.csv`](results/test_photos.csv) lists every photo
with its archive number and SHA-256.

## The tested program

Version 2.0.0 was frozen on 27 December 2026, before the test photos were downloaded.
[`FROZEN.sha256`](FROZEN.sha256) holds the hashes of the source and the networks from that moment:

```bash
shasum -a 256 -c FROZEN.sha256
```

The program that ran the test is attached to [release 2.0.0](https://github.com/ankthba/stilb/releases/tag/v2.0.0).
Its hash is printed in the paper. Built from this source with Rust 1.93.0 and the linker of Xcode 27.0 on a Mac
with an Apple chip, the program differs from it only in the 16-byte build id that the linker adds and in the
signature hash over it. An older linker from Apple arranged the program differently, so that most of its bytes
differed, but it packed two test crops to the same files. `.cargo/config.toml` is newer than the freeze. It only
turns on faster instructions in builds for Intel and AMD.

Builds for ARM and for x86-64, the latter run under emulation on the same Mac, wrote identical files for six
small crops, so a photo packed on one should unpack on the other. If a computer calculates differently, the
checksum shows it and `unpack` writes nothing.

## Contents

| Path | What it is |
|------|------------|
| [`src/`](src/) | The coder. `main.rs`: file format and level weights. `cam.rs`, `under.rs`: the camera's own arithmetic. `model.rs`: coding order, mixing, quantile tree. `ols.rs`: least-squares predictors. `wide.rs`: sums over wide areas around a sample, as inputs. `net.rs`: the network and its learning. `ac.rs`, `fmath.rs`, `simd.rs`: arithmetic coder, math that gives the same bits on every computer, vector code. |
| [`nets/`](nets/) | The two trained networks, for Bayer and for X-Trans. |
| [`extract/`](extract/) | Turns a camera's raw file into a PGM file, with LibRaw. |
| [`results/`](results/) | The measurements behind the tables and charts of the paper. |
| [`theory/`](theory/) | Numerical checks of the formulas, and the scenes with known information content. |
| [`training/`](training/) | How the networks were trained: scripts, logs and the list of photos. |

## Known weaknesses

The tested version is frozen, so these stay as they are. In every case `unpack` returns exactly the samples
that `pack` has read.

- If the top of a photo is one constant value over its whole width, as in a blown-out sky, the network learns
  something wrong there and the file grows, by up to 13% in small constructed examples and by 21% in a small
  crop of a real photo.
- `pack` does not notice a PGM file that is one byte too long. If the extra byte stands right behind the header,
  all samples are read shifted and a wrong picture is stored. The files from `extract` are correct.
- The checksum covers the samples, not the colour pattern in the header.
- Some Nikon Z bodies (seen in the Z5, Z6 II and Z7) multiply some rows by gains of their own. Stilb makes
  only partial use of that.

## Use of AI tools

I developed this work with Anthropic's Claude as a collaborator on the algorithm, proofs, code, experiments,
and writing. Any errors are my own.

## License

No license has been chosen yet for Stilb itself. The program attached to the release also contains the Rust
standard library and small libraries that come with it, mostly under MIT or Apache-2.0. Rust's own file of
notices for the standard library is attached to the release as `RUST-NOTICES.html`. It leaves out two of the
small libraries, addr2line and object, which are both under Apache-2.0 or MIT.
