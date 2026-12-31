# scenes.py DIR [PROGRAM] : random scenes whose information content is known exactly. Needs numpy.
# Every scene is a Gaussian field with a 1/f^2 spectrum plus white noise with a spread of 12 levels, rounded, 768 x 768 samples.
# Without PROGRAM the script only writes the scenes to DIR and prints their information content.
# With PROGRAM (for example target/release/rawcodec) it also packs them and prints how many bits per sample the files need beyond it.
import os, re, subprocess, sys
import numpy as np
N, NOISE, MEAN = 768, 12.0, 3000.0
RATIOS = [0, .003, .01, .03, .1, .3, 1, 3]  # gamma of Corollary 2: power of the scene over that of the noise at the edge of the frequency disc

def spectrum(q):  # power of the scene at every frequency
    w = 2 * np.pi * np.fft.fftfreq(N); r2 = w[:, None] ** 2 + w[None, :] ** 2; r2[0, 0] = np.inf; return 4 * np.pi * q * NOISE ** 2 / r2

def scene(q, seed):
    r = np.random.default_rng(seed); s = np.fft.ifft2(np.fft.fft2(r.standard_normal((N, N))) * np.sqrt(spectrum(q))).real if q else np.zeros((N, N))
    return np.rint(MEAN + s + NOISE * r.standard_normal((N, N))).astype(np.int32)

def information(a, q):  # bits per sample of this very picture, -log2 of its probability; rounding counts as noise of variance 1/12
    v = spectrum(q) + NOISE ** 2 + 1 / 12; power = np.abs(np.fft.fft2(a - MEAN)) ** 2 / N ** 2
    return float((.5 * np.log2(2 * np.pi * v) + power / (2 * v) * np.log2(np.e)).mean())

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit('usage: python3 scenes.py DIR [PROGRAM]')
    d, program = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None; os.makedirs(d, exist_ok=True)
    for i, q in enumerate(RATIOS):
        f = os.path.join(d, f'scene_{q}.pgm'); a = scene(q, 100 + i); assert 0 < a.min() and a.max() < 16383
        with open(f, 'wb') as o: o.write(b'P5\n# cfa 2 0112\n%d %d\n65535\n' % (N, N)); o.write(a.astype('>u2').tobytes())
        info = information(a, q); text = f'gamma {q:<5}  information {info:.4f} bits per sample'
        if program:
            packed = f[:-4] + '.stilb'; subprocess.run([program, 'pack', f, packed], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            b = 8 * os.path.getsize(packed) / N ** 2; text += f'   packed {os.path.getsize(packed)} bytes = {b:.4f} bits, {b - info:+.4f}'
        print(text, flush=True)
