#!/usr/bin/env python3
"""
extract_partials.py - turn a normalized clip into partial ratios and amplitude envelopes.
"""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import find_peaks, get_window, resample_poly

SR = 44100
NFFT = 2048
HOP = 220
DF = SR / NFFT
AMP_SCALE = 2.0 / np.sum(get_window("hann", NFFT))   


def load(path):
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(axis=1)
    x = x - np.mean(x)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
        print(f"resampled {sr} -> {SR} Hz")
    return x


def parabolic(spec, p):
    """Fractional peak position near bin p using log-magnitude parabola."""
    if p <= 0 or p >= len(spec) - 1:
        return float(p)
    a, b, c = (np.log(spec[p - 1] + 1e-12), np.log(spec[p] + 1e-12), np.log(spec[p + 1] + 1e-12))
    d = a - 2 * b + c
    return p + (0.5 * (a - c) / d if d != 0 else 0.0)


def snap_peak(spec, f, tol=0.03):
    """Snap an approximate frequency to the nearest strong spectral peak (refined, in Hz)."""
    lo = max(1, int(f * (1 - tol) / DF))
    hi = min(len(spec) - 2, int(f * (1 + tol) / DF) + 1)
    if hi <= lo:
        return f
    p = lo + int(np.argmax(spec[lo:hi + 1]))
    return parabolic(spec, p) * DF


def auto_peaks(spec, n, f_lo=80.0, f_hi=12000.0):
    lo, hi = int(f_lo / DF), int(f_hi / DF)
    sub = spec[lo:hi]
    peaks, _ = find_peaks(sub, height=sub.max() * 10 ** (-50 / 20), distance=2)
    peaks = peaks + lo
    peaks = peaks[np.argsort(spec[peaks])[::-1][:n]]
    return sorted(parabolic(spec, int(p)) * DF for p in peaks)


def envelopes(S, freqs_hz):
    """Band-max amplitude envelope per partial. S: (bins, frames) amplitude-scaled STFT."""
    bins = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    f = np.array(freqs_hz)
    amps = []
    for i, fi in enumerate(f):
        gaps = [abs(fi - fj) for j, fj in enumerate(f) if j != i]
        hw = 0.03 * fi
        if gaps:
            hw = min(hw, 0.4 * min(gaps))
        hw = max(hw, DF)
        idx = np.where((bins >= fi - hw) & (bins <= fi + hw))[0]
        if len(idx) == 0:
            idx = [int(np.argmin(np.abs(bins - fi)))]
        amps.append(S[idx].max(axis=0))
    return np.array(amps)


def resynth(ratios, f0, amps, n_samples):
    t = np.arange(n_samples) / SR
    frame_t = np.arange(amps.shape[1]) * HOP / SR
    phi = np.random.default_rng(0).uniform(0, 2 * np.pi, len(ratios))
    y = np.zeros(n_samples)
    for r, a, p in zip(ratios, amps, phi):
        f = r * f0
        if f < 0.49 * SR:
            y += np.interp(t, frame_t, a) * np.sin(2 * np.pi * f * t + p)
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--harmonic", action="store_true")
    mode.add_argument("--freqs", type=float, nargs="+")
    mode.add_argument("--auto", type=int, metavar="N")
    ap.add_argument("--f0", type=float, default=None, help="fundamental in Hz (harmonic mode)")
    ap.add_argument("--n", type=int, default=40, help="max harmonics in --harmonic mode (default 40)")
    ap.add_argument("--avg-frames", type=int, default=40,
                    help="frames averaged to locate peaks (default 40 = first 200 ms)")
    ap.add_argument("--outdir", type=Path, default=Path("analysis"))
    args = ap.parse_args()

    name = args.wav.stem
    args.outdir.mkdir(parents=True, exist_ok=True)
    x = load(args.wav)
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=HOP, window="hann")) * AMP_SCALE
    n_frames = S.shape[1]
    avg = S[:, :args.avg_frames].mean(axis=1)

    # decide partial frequencies (Hz)
    if args.harmonic:
        f0 = args.f0
        if f0 is None:
            f0s, _, _ = librosa.pyin(x, fmin=80, fmax=1500, sr=SR, frame_length=NFFT, hop_length=HOP)
            f0 = float(np.nanmedian(f0s))
            print(f"pyin f0 estimate: {f0:.2f} Hz")
        K = min(args.n, int(0.45 * SR / f0))
        freqs = [k * f0 for k in range(1, K + 1)]
        print("check: first harmonics vs. nearest spectral peak (cents off):")
        for k in range(1, min(6, K + 1)):
            pk = snap_peak(avg, k * f0, tol=0.02)
            print(f"   k={k}: {pk:8.1f} Hz  ({1200 * np.log2(pk / (k * f0)):+.1f} c)")
    elif args.freqs:
        freqs = sorted(snap_peak(avg, f) for f in args.freqs)
        f0 = freqs[0]
    else:
        freqs = auto_peaks(avg, args.auto)
        f0 = freqs[0]

    freqs = [f for f in freqs if f < 0.45 * SR]
    f0 = freqs[0] if not args.harmonic else f0
    ratios = np.array(freqs) / f0
    amps = envelopes(S, freqs)

    print(f"\n{name}: f0 = {f0:.2f} Hz, {len(ratios)} partials, {n_frames} frames")
    print("ratios:", np.round(ratios, 3).tolist())
    peak_db = 20 * np.log10(amps.max(axis=1) / amps.max() + 1e-9)
    print("peak level of each partial (dB re strongest):", np.round(peak_db, 1).tolist())

    # write text files for Pd
    stride = n_frames + 3
    flat = []
    for row in amps:
        flat.extend([row[0]] + row.tolist() + [row[-1], row[-1]])
    (args.outdir / f"{name}_ratios.txt").write_text("\n".join(f"{r:.6f}" for r in ratios) + "\n")
    (args.outdir / f"{name}_amps.txt").write_text("\n".join(f"{a:.6f}" for a in flat) + "\n")
    (args.outdir / f"{name}_f0.txt").write_text(f"{f0:.4f}\n")
    with open(args.outdir / f"{name}.json", "w") as f:
        json.dump({"name": name, "f0": f0, "hop_ms": 1000.0 * HOP / SR, "stride": stride,
                   "ratios": [round(float(r), 5) for r in ratios],
                   "amps": [[round(float(v), 5) for v in row] for row in amps]}, f)

    # rough resynthesis
    y = resynth(ratios, f0, amps, len(x))
    sf.write(args.outdir / f"{name}_resynth.wav", y / max(1.0, np.max(np.abs(y)) / 0.95), SR)

    print(f"\nPd: ratios array size {len(ratios)}, amps array size {len(flat)} (stride {stride}).")
    print(f"Playback position runs 0..{n_frames - 1} frames; one frame = {1000.0 * HOP / SR:.3f} ms, "
          f"so the full clip takes {1000.0 * (n_frames - 1) * HOP / SR:.0f} ms.")


if __name__ == "__main__":
    main()
