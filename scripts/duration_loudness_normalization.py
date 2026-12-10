#!/usr/bin/env python3
"""
For each WAV in INPUT_DIR:
  1. convert to mono and removes DC offset
  2. trim leading silence and re-pads to a fixed length
  3. applies a short fade-in and fade-out,
  4. measures integrated loudness (LUFS) and applies gain to hit the target
  5. makes sure nothing clips
  6. writes the result to OUTPUT_DIR.

Usage:
    python normalize_clips.py recorded/ stimuli/ --target -23 --fade-out-ms 60 --trim-head-db -40
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import pyloudnorm as pyln


def load_mono(path):
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(axis=1)                 
    x = x - np.mean(x)                 
    return x, sr


def trim_head(x, thresh_db):
    peak = np.max(np.abs(x))
    if peak == 0:
        return x, 0
    start = int(np.argmax(np.abs(x) > peak * 10 ** (thresh_db / 20)))
    return x[start:], start


def fix_length(x, n):
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def apply_fades(x, sr, fade_out_ms):
    x = x.copy()
    n_out = int(sr * fade_out_ms / 1000)
    if n_out > 0:
        x[-n_out:] *= 0.5 * (1 + np.cos(np.pi * np.arange(n_out) / n_out))
    return x


def measure(x, sr):
    """Return level, either LUFS or RMS."""
    try:
        lufs = pyln.Meter(sr).integrated_loudness(x)
        if np.isfinite(lufs):
            return float(lufs), "LUFS"
    except Exception:
        pass
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    return float(20 * np.log10(rms)), "RMS"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--target", type=float, default=-23.0, help="target loudness in LUFS (default -23)")
    ap.add_argument("--peak-limit-db", type=float, default=-1.0,
                    help="max allowed sample peak in dBFS after gain (default -1)")
    ap.add_argument("--dur", type=float, default=1.0, help="final length in seconds (default 1.0)")
    ap.add_argument("--fade-out-ms", type=float, default=60.0)
    ap.add_argument("--trim-head-db", type=float, default=None,
                    help="if set (e.g. -40), trim leading silence below this level, then re-pad to --dur")
    args = ap.parse_args()

    files = sorted(args.input_dir.glob("*.wav"))
    if not files:
        sys.exit(f"No .wav files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    sr0 = None
    for p in files:
        x, sr = load_mono(p)
        if sr0 is None:
            sr0 = sr
        elif sr != sr0:
            sys.exit(f"Sample rate mismatch: {p.name} is {sr}, expected {sr0}")
        if np.max(np.abs(x)) < 1e-6:
            print(f"{p.name} is silent, skipping")
            continue
        trimmed_ms = 0.0
        if args.trim_head_db is not None:
            x, start = trim_head(x, args.trim_head_db)
            trimmed_ms = 1000.0 * start / sr
        n = int(round(args.dur * sr))
        if len(x) < n:
            print(f"{p.name} is only {len(x) / sr:.3f}s after trimming, "
                  f"zero-padding to {args.dur}s.")
        elif args.trim_head_db is not None:
            print(f"{p.name}: trimmed {trimmed_ms:.0f} ms from the head")
        x = fix_length(x, n)
        x = apply_fades(x, sr, args.fade_out_ms)
        level, method = measure(x, sr)
        clips.append({"name": p.stem, "x": x, "level": level, "method": method,
                      "peak": float(np.max(np.abs(x)))})

    peak_limit = 10 ** (args.peak_limit_db / 20)
    target = args.target
    for c in clips:
        max_gain_db = 20 * np.log10(peak_limit / c["peak"])
        max_target = c["level"] + max_gain_db
        target = min(target, max_target)
    if target < args.target - 1e-9:
        print(f"\nTarget lowered from {args.target:.1f} to {target:.1f} so no clip exceeds "
              f"{args.peak_limit_db} dBFS.")

    log = []
    for c in clips:
        gain_db = target - c["level"]
        y = c["x"] * 10 ** (gain_db / 20)
        peak_db = 20 * np.log10(np.max(np.abs(y)))
        sf.write(args.output_dir / f"{c['name']}.wav", y, sr0, subtype="PCM_24")
        log.append({"name": c["name"], "method": c["method"], "before": round(c["level"], 2),
                    "gain_db": round(gain_db, 2), "peak_dbfs": round(peak_db, 2)})

    with open(args.output_dir / "loudness_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)

    print(f"\n{'name':<32}{'method':<7}{'before':>9}{'gain dB':>9}{'peak dBFS':>11}")
    print("-" * 68)
    for r in log:
        print(f"{r['name']:<32}{r['method']:<7}{r['before']:>9}{r['gain_db']:>9}{r['peak_dbfs']:>11}")
    n_rms = sum(r["method"] == "RMS" for r in log)
    if n_rms:
        print(f"\n{n_rms} clip(s) used the RMS fallback; check them by ear against the rest.")
    print(f"\nWrote {len(log)} files to {args.output_dir} (target {target:.1f})")


if __name__ == "__main__":
    main()

