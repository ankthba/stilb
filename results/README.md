# Results

The measurements behind the paper. All sizes are bytes of pixel data, except `camera_file` in `sizes.csv` and
`file_bytes` in `test_photos.csv`: these are the size of the camera's whole file, with previews and metadata.
`python3 summary.py` prints the summary of the test from `sizes.csv`.

| File | What it holds | In the paper |
|------|---------------|--------------|
| `test_photos.csv` | The 36 photos drawn for the test: number in the archive [raw.pixls.us](https://raw.pixls.us), SHA-256 of the raw file, size of the mosaic, colour pattern (for X-Trans only the first four of its 36 digits). One could not be used. | Section 6.1 |
| `sizes.csv` | The size of every test photo with every coder, and how the unpacking was checked. | Figure 6, Tables 1 and 8 |
| `calm_areas.csv` | The calmest tenth of the small areas in nine tuning crops, one row per half-octave of brightness and camera: brightness above black and measured noise, both in levels, and the bits per sample that Stilb spends there. Two of the cameras (Nikon D7200 and Pentax K-70) use only a part of the levels. For them the bits that this saves are added back. | Figure 2 |
| `fujifilm_arithmetic.csv` | Fujifilm crops, coded as recorded and with the camera's arithmetic undone. | Table 2 |
| `camera_gains.csv` | Hidden digital gains of six cameras, the loss that theorem 4 predicts for them, and the loss measured, in bits per sample. | Table 3 |
| `scenes.csv` | Gaussian scenes with known information content. `scene_to_noise` is the γ of Corollary 2. | Figure 7a |
| `digital_gain.csv` | One scene recorded with 14 gains, and the loss of each coder against gain 1. What rounding destroys at gains below 1 (`destroyed_by_rounding`) does not count as a loss. | Figure 7b |
| `known_noise.csv` | Pictures with known noise: bits per sample that each coder needs beyond the entropy of the noise. | Table 4 |
| `ablation.csv` | Ten tuning crops, coded with one part of Stilb removed or replaced at a time. | Table 5 |
| `speed.csv` | Speed and memory (in units of 10⁹ bytes), one program at a time on an Apple M5 Pro. | Section 7 |

About the columns of `sizes.csv`:

- `stilb` is the size of the packed file.
- `flz` is the smallest of three runs of FLZ 2.2: its raw coder as it is, the same without the division into
  independent bands, and its program on the raw file itself.
- `jpeg_xl` is JPEG XL 0.11.2 at slow settings, in the best of several arrangements of the samples.
- `rawic` and `vector_prediction` are code lengths, without the overhead of a file. They are empty for X-Trans photos.
- `camera_stream` is the compressed data in the camera's own file, without previews and metadata. It is given only
  where the camera had compressed without loss.
- `stored_exactly_by_camera` is `no` for seven files that the camera had compressed with loss and three in an older
  Panasonic format that rounds large differences.

About the rivals in `speed.csv`: JPEG XL ran on one core, at the settings of the test. FLZ ran in its normal mode on all
cores. Its times are the ones it prints itself, to a tenth of a second. Packing, unpacking and checking together took it
0.066 seconds per megapixel, and Stilb needs about 380 times as long to pack and unpack its crop of the same photo.
