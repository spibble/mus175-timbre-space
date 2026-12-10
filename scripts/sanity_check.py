#!/usr/bin/env python3
"""
scan_samples.py - find clean, stable-pitch notes at a target pitch in a sample library.

For every audio file under ROOT it:
  1. splits the file into note segments by silence (handles Iowa-style chromatic runs),
  2. does a fast pitch check (librosa.yin) and keeps segments near the target note,
  3. runs pyin on those, measures f0 stability over the first DUR seconds,
  4. flags clipping, short segments, and low voicing,
  5. prints a table and writes a CSV; optionally exports the good segments as WAVs.

Usage:
    pip install librosa soundfile numpy
    python scan_samples.py raw/ --note Eb4 --out candidates.csv
    python scan_samples.py raw/ --note Eb4 --export prep_candidates/

Notes:
  - MP3 loading needs ffmpeg (or audioread) installed.
  - Stability = spread (5th-95th percentile) of f0 in cents after skipping the attack.
      <= 25 cents  -> STABLE      (about +/-12 cents)
      <= 50 cents  -> BORDERLINE
      >  50 cents  -> UNSTABLE    (vibrato, glide, or a bad pitch track)
  - Mallet instruments decay fast, so pyin may mark many frames unvoiced.
    "LOW_VOICING" on marimba/vibraphone is expected: audition those by ear.
  - If notes in a run file are legato (no silence between them), the silence split
    will merge them. Raise --top-db (e.g. 50) or split those files by hand.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

AUDIO_EXT = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg"}
SR = 44100
HOP = 256
FRAME = 2048


def cents(a_hz, b_hz):
    return 1200.0 * np.log2(a_hz / b_hz)


def quick_pitch_ok(seg, sr, target_hz, window_cents, skip_s, dur_s):
    """Cheap yin check: is the median pitch within window_cents of target?"""
    x = seg[: int(dur_s * sr)]
    if len(x) < FRAME * 2:
        return False
    f0 = librosa.yin(x, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
                     sr=sr, frame_length=FRAME, hop_length=HOP)
    t = librosa.times_like(f0, sr=sr, hop_length=HOP)
    f0 = f0[t >= skip_s]
    if len(f0) < 5:
        return False
    return abs(cents(np.median(f0), target_hz)) <= window_cents


def analyze_segment(seg, sr, target_hz, dur_s, skip_s):
    x = seg[: int(dur_s * sr)]
    f0, voiced, _ = librosa.pyin(
        x, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
        sr=sr, frame_length=FRAME, hop_length=HOP,
    )
    t = librosa.times_like(f0, sr=sr, hop_length=HOP)
    late = t >= skip_s
    ok = voiced & late & np.isfinite(f0)
    if ok.sum() < 5:
        return None
    med = float(np.median(f0[ok]))
    dev = cents(f0[ok], med)
    spread = float(np.percentile(dev, 95) - np.percentile(dev, 5))
    return {
        "median_f0": med,
        "offset_cents": float(cents(med, target_hz)),
        "spread_cents": spread,
        "voiced_frac": float(ok.sum() / max(1, late.sum())),
    }


def verdict(info, peak, seg_len_s, dur_s, min_voiced):
    flags = []
    if info["spread_cents"] <= 25:
        stab = "STABLE"
    elif info["spread_cents"] <= 50:
        stab = "BORDERLINE"
    else:
        stab = "UNSTABLE"
    if info["voiced_frac"] < min_voiced:
        flags.append("LOW_VOICING")
    if peak >= 0.99:
        flags.append("CLIPPED")
    if seg_len_s < dur_s:
        flags.append("SHORT")
    return stab, flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="folder of audio files (searched recursively)")
    ap.add_argument("--note", default="Eb4", help="target note name, e.g. Eb4 (default)")
    ap.add_argument("--tol-cents", type=float, default=50.0,
                    help="max distance from target pitch to count as that note (default 50)")
    ap.add_argument("--dur", type=float, default=0.7, help="analysis window in seconds (default 0.7)")
    ap.add_argument("--skip", type=float, default=0.05,
                    help="ignore the first N seconds (attack transient) when judging pitch (default 0.05)")
    ap.add_argument("--top-db", type=float, default=40.0, help="silence threshold for splitting (default 40)")
    ap.add_argument("--min-voiced", type=float, default=0.6,
                    help="voiced-frame fraction below which LOW_VOICING is flagged (default 0.6)")
    ap.add_argument("--min-seg", type=float, default=0.15, help="ignore segments shorter than this (s)")
    ap.add_argument("--out", type=Path, default=Path("candidates.csv"))
    ap.add_argument("--export", type=Path, default=None,
                    help="if set, write STABLE/BORDERLINE segments here as WAVs")
    args = ap.parse_args()

    target_hz = float(librosa.note_to_hz(args.note))
    files = sorted(p for p in args.root.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    if not files:
        sys.exit(f"No audio files found under {args.root}")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, path in enumerate(files, 1):
        rel = path.relative_to(args.root)
        print(f"[{i}/{len(files)}] {rel}", file=sys.stderr)
        try:
            y, sr = librosa.load(path, sr=SR, mono=True)
        except Exception as e:  # unreadable or missing codec
            print(f"   could not load: {e}", file=sys.stderr)
            continue
        if len(y) == 0:
            continue

        intervals = librosa.effects.split(y, top_db=args.top_db, frame_length=FRAME, hop_length=512)
        for k, (s, e) in enumerate(intervals):
            seg = y[s:e]
            seg_len = len(seg) / sr
            if seg_len < args.min_seg:
                continue
            if not quick_pitch_ok(seg, sr, target_hz, args.tol_cents + 25, args.skip, args.dur):
                continue
            info = analyze_segment(seg, sr, target_hz, args.dur, args.skip)
            if info is None or abs(info["offset_cents"]) > args.tol_cents:
                continue
            peak = float(np.max(np.abs(seg)))
            stab, flags = verdict(info, peak, seg_len, args.dur, args.min_voiced)
            row = {
                "file": str(rel),
                "segment": k,
                "start_s": round(s / sr, 3),
                "length_s": round(seg_len, 3),
                "median_f0": round(info["median_f0"], 2),
                "offset_cents": round(info["offset_cents"], 1),
                "spread_cents": round(info["spread_cents"], 1),
                "voiced_frac": round(info["voiced_frac"], 2),
                "peak": round(peak, 3),
                "stability": stab,
                "flags": " ".join(flags),
            }
            rows.append(row)
            if args.export and stab in ("STABLE", "BORDERLINE"):
                out = args.export / f"{path.stem}_seg{k}.wav"
                sf.write(out, seg, sr)

    if not rows:
        sys.exit(f"No segments near {args.note} found. Try a larger --tol-cents or a different --note.")

    order = {"STABLE": 0, "BORDERLINE": 1, "UNSTABLE": 2}
    rows.sort(key=lambda r: (order[r["stability"]], r["file"], r["segment"]))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nCandidates near {args.note} ({target_hz:.2f} Hz):\n")
    hdr = f"{'stability':<11}{'spread':>7}{'offset':>8}{'voiced':>8}{'len':>6}  {'file (segment)':<60} flags"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        name = f"{r['file']} (#{r['segment']})"
        print(f"{r['stability']:<11}{r['spread_cents']:>7}{r['offset_cents']:>8}"
              f"{r['voiced_frac']:>8}{r['length_s']:>6}  {name:<60} {r['flags']}")
    n_good = sum(r["stability"] == "STABLE" for r in rows)
    print(f"\n{len(rows)} candidate segments, {n_good} STABLE. CSV written to {args.out}")


if __name__ == "__main__":
    main()
