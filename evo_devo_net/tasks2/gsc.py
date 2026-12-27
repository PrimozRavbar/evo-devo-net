"""Google Speech Commands v2 (35 words), standard split (validation_list / testing_list), as a
regime-A readout task. Data: data/gsc/raw (speech_commands_v0.02.tar.gz from
storage.googleapis.com/download.tensorflow.org). Features: 16 kHz, zero-padded / cut to 1 s,
log-mel (N_MEL = 40 bands, 25 ms Hann window, 10 ms hop, 512-pt FFT, 20-7600 Hz) -> (T = 101, 40)
frames, then a global standardisation (mean / sd per band over the train split). Cached as
float16 npy (data/gsc/gsc_mel40_{train,val,test}_{X,y}.npy).
Readout (same for every arm): [final state, mean state] ridge, 35 classes, alpha by val."""
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DIR = os.path.join(ROOT, "data", "gsc")
RAW = os.path.join(DIR, "raw")
SR, N_MEL, NFFT, WIN, HOP = 16000, 40, 512, 400, 160
T_FR = 1 + (SR - WIN) // HOP                      # 98 frames with no padding of the signal
WORDS = sorted(d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d)) and not d.startswith("_")) \
    if os.path.isdir(RAW) else []
NCLS = 35


def mel_fb(n_mel=N_MEL, nfft=NFFT, sr=SR, fmin=20.0, fmax=7600.0):
    hz2m = lambda f: 2595 * np.log10(1 + f / 700.0)
    m2hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    pts = m2hz(np.linspace(hz2m(fmin), hz2m(fmax), n_mel + 2))
    fr = np.fft.rfftfreq(nfft, 1.0 / sr)
    fb = np.zeros((n_mel, len(fr)))
    for i in range(n_mel):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((fr - lo) / (c - lo), (hi - fr) / (hi - c)), 0, None)
    return fb


_FB, _HANN = mel_fb(), np.hanning(WIN)


def logmel(x):
    """x (16000,) float -> (T_FR, N_MEL) log-mel."""
    idx = np.arange(WIN)[None] + HOP * np.arange(T_FR)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * _HANN, NFFT)) ** 2
    return np.log(P @ _FB.T + 1e-6)


def _split_files():
    rd = lambda f: set(open(os.path.join(RAW, f)).read().split())
    va, te = rd("validation_list.txt"), rd("testing_list.txt")
    tr = []
    for w in WORDS:
        for f in sorted(os.listdir(os.path.join(RAW, w))):
            p = f"{w}/{f}"
            if p not in va and p not in te:
                tr.append(p)
    return {"train": tr, "val": sorted(va), "test": sorted(te)}


def _build():
    from scipy.io import wavfile
    sp = _split_files()
    cls = {w: i for i, w in enumerate(WORDS)}
    out = {}
    for k, files in sp.items():
        X = np.empty((len(files), T_FR, N_MEL), np.float32)
        for i, p in enumerate(files):
            _, x = wavfile.read(os.path.join(RAW, p))
            x = x.astype(np.float64) / 32768.0
            x = np.pad(x[:SR], (0, max(0, SR - len(x))))
            X[i] = logmel(x)
        out[k] = (X, np.array([cls[p.split("/")[0]] for p in files], np.int64))
    mu = out["train"][0].mean((0, 1))
    sd = out["train"][0].std((0, 1)) + 1e-6
    for k, (X, y) in out.items():
        np.save(os.path.join(DIR, f"gsc_mel40_{k}_X.npy"), ((X - mu) / sd).astype(np.float16))
        np.save(os.path.join(DIR, f"gsc_mel40_{k}_y.npy"), y)


def data():
    """{split: (X (B, T_FR, 40) float16 mmap, y)} for train / val / test."""
    if not os.path.exists(os.path.join(DIR, "gsc_mel40_test_y.npy")):
        _build()
    return {k: (np.load(os.path.join(DIR, f"gsc_mel40_{k}_X.npy"), mmap_mode="r"),
                np.load(os.path.join(DIR, f"gsc_mel40_{k}_y.npy"))) for k in ("train", "val", "test")}
