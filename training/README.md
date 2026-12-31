# Training

These files record how the two networks in `nets/` were made. The scripts are kept as they were run, on a Mac with an
Apple chip and PyTorch. They are not a finished tool.

| File | What it is |
|------|------------|
| `photos.csv` | The 438 photos of the training set and the 13 that decided which snapshot was kept, with their numbers in the archive [raw.pixls.us](https://raw.pixls.us) where we recorded them, and the photos used for tuning. |
| `stream.py` | The training. Several copies of the coder run on random crops and hand their samples to the trainer. |
| `train6.py` | The network, its loss and its scoring, used by `stream.py`. |
| `export.py` | Writes a trained network in the format of `nets/`. |
| `bayer.log`, `xtrans.log` | The logs of the two runs that made the networks. A star marks a snapshot that was kept because it was the best so far. |

The inputs of the network come from the coder itself, in a build with experiment switches:

```bash
cargo build --release --features tune
```

```bash
RN_NET=none RN_SUB=96 RN_DUMP=samples.bin target/release/rawcodec size crop.pgm
```

`RN_NET=none` switches the built-in network off. Set it for `stream.py` too: the coder had no network of its own when
these networks were trained. The command writes 96 of every 256 samples, drawn at random, without filled autofocus pixels. A record holds the 179
inputs as 16-bit integers in units of 1/1024, then four 32-bit floats: the two ends of the interval that the sample
fills, the cost of the sample in bits for the coder without a network, and the class of its position.

`stream.py` expects a folder with the crops (624 x 624 samples, as PGM files), a list of them in `nn/list6.txt` and
the names of the 13 photos in `nn/val.txt`. It also reads samples recorded with the command above: of some training
crops, to start with, from `nn/t6/`, and of the 13 photos, on which it scores the snapshots, from `nn/v6/`. The
photos are in the public domain, but they are not copied here.
