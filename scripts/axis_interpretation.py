#!/usr/bin/env python3
"""
axis_interpretation.py - what do the two MDS dimensions actually mean?

Property fitting ("PROFIT"): regress interpretable acoustic descriptors onto
each MDS coordinate, so a position (x, y) can be read as a set of sound
properties instead of an average of timbres. The same fit is the control law
explorer.html uses: position -> descriptor targets -> synthesis.

Reads   analysis/data_files/*.json  and  timbre_space_2d.csv
Writes  analysis/axis_features.csv  (features + coordinates)
        analysis/axis_interpretation.txt (fit report)
        analysis/axis_model.json    (model + per-anchor residual, read by the page)
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path("analysis/data_files")
CSV_IN = Path("timbre_space_2d.csv")
OUT_CSV = Path("analysis/axis_features.csv")
OUT_TXT = Path("analysis/axis_interpretation.txt")
OUT_JSON = Path("analysis/axis_model.json")

ONSET = 0.05        # leading-silence threshold, same as explorer.html
FLOOR_DB = -60.0    # tails below this are extraction noise, not decay
RIDGE = 1.0         # shrinkage in standardised units; n=17 with 9 descriptors
N_PERM = 1000
SEED = 0

WORDS = {
    "log_attack": ("longer attack", "shorter attack"),
    "centroid_onset": ("brighter onset", "darker onset"),
    "centroid_sustain": ("brighter sustain", "darker sustain"),
    "brightness_slope": ("gets brighter", "gets darker"),
    "spread": ("wider spectrum", "narrower spectrum"),
    "flux": ("more restless", "steadier"),
    "odd_even": ("more odd-harmonic", "more even-harmonic"),
    "sustain_db": ("louder tail", "faster fade"),
    "decay_db_s": ("slower decay", "faster decay"),
}


def features(d, f0_ref):
    """Acoustic descriptors from the partial amplitude matrix. amps: (P, T)."""
    amps = np.asarray(d["amps"], dtype=float)          # partial x frame
    ratios = np.asarray(d["ratios"], dtype=float)
    hop = float(d["hop_ms"]) / 1000.0
    freqs = ratios * f0_ref        # pitch-locked, as the explorer plays them

    # onset-align first: the page trims the same leading silence, and the time
    # descriptors mean nothing on a clip with 350 ms of silence in front of it
    env = amps.sum(axis=0)
    on = int(np.argmax(env >= ONSET * env.max()))
    amps = amps[:, on:]
    t = np.arange(amps.shape[1]) * hop

    energy = amps.sum(axis=0) + 1e-12
    peak_i = int(np.argmax(energy))
    # log attack time, in seconds, re 90% of peak
    above = np.where(energy >= 0.9 * energy[peak_i])[0]
    attack = t[above[0]] if len(above) else 0.0

    def centroid(frame0, frame1):
        a = amps[:, frame0:frame1].mean(axis=1) + 1e-12
        return float(np.sum(a * np.log2(freqs)) / np.sum(a))

    def spread(frame0, frame1):
        a = amps[:, frame0:frame1].mean(axis=1) + 1e-12
        c = centroid(frame0, frame1)
        return float(np.sqrt(np.sum(a * (np.log2(freqs) - c) ** 2) / np.sum(a)))

    onset = centroid(0, max(1, min(12, amps.shape[1])))
    sustain = centroid(min(60, amps.shape[1] - 1), amps.shape[1])

    # spectral flux: how much the spectrum changes frame to frame (normalised)
    A = amps / (amps.sum(axis=0, keepdims=True) + 1e-12)
    flux = float(np.mean(np.abs(np.diff(A, axis=1))) * amps.shape[0] * 2)

    # odd / even harmonic balance (dB), harmonic partials only
    k = np.round(ratios).astype(int)
    harm = np.abs(ratios - k) < 0.08
    odd = amps[harm & (k % 2 == 1)].sum()
    even = amps[harm & (k % 2 == 0)].sum()
    odd_even = float(20 * np.log10((odd + 1e-12) / (even + 1e-12)))

    # inharmonicity: amplitude-weighted distance of partials from the harmonic grid
    w = amps.sum(axis=1) + 1e-12
    inharm = float(np.sum(w * np.abs(ratios - k)) / np.sum(w))

    # plucked vs sustained: energy at 300-500 ms relative to peak
    lo, hi = min(60, len(energy) - 1), min(100, len(energy))
    tail = energy[lo:hi].mean() if hi > lo else energy[-1]
    sustain_db = max(FLOOR_DB, float(20 * np.log10((tail + 1e-12) / energy[peak_i])))

    # decay rate over the first 150 ms after the peak, dB/s. Every clip ends with
    # its own 60 ms fade and two of them are cut while still at full level, so
    # the tail end is not a decay measurement.
    decay = 0.0
    end = min(len(energy), peak_i + 30)
    if end - peak_i >= 20:
        seg = 20 * np.log10(energy[peak_i:end] + 1e-12)
        keep = seg >= seg[0] + FLOOR_DB
        if keep.sum() >= 5:
            decay = float(np.polyfit(t[peak_i:end][keep], seg[keep], 1)[0])
    decay = max(-200.0, min(12.0, decay))

    return {
        "log_attack": float(np.log10(max(attack, 1e-3))),
        "centroid_onset": onset,
        "centroid_sustain": sustain,
        "brightness_slope": sustain - onset,
        "spread": spread(0, amps.shape[1]),
        "flux": flux,
        "odd_even": odd_even,
        "inharmonicity": inharm,
        "sustain_db": sustain_db,
        "decay_db_s": decay,
    }


def ridge(A, Y):
    """Ridge regression with the intercept left unpenalised."""
    pen = np.eye(A.shape[1]) * RIDGE
    pen[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + pen, A.T @ Y)


def word(key, coef):
    up, down = WORDS[key]
    return up if coef > 0 else down


def main():
    coords = {}
    with open(CSV_IN) as f:
        for row in csv.DictReader(f):
            coords[row[""]] = (float(row["dim1"]), float(row["dim2"]))
    names = list(coords)

    raw = {n: json.load(open(DATA / f"{n}.json")) for n in names}
    f0_ref = float(np.median([raw[n]["f0"] for n in names]))
    feats = {n: features(raw[n], f0_ref) for n in names}

    # constant descriptors carry no timbre information once every sound is
    # played at the reference pitch, so drop them (f0 and inharmonicity today)
    keys = list(feats[names[0]])
    M = np.array([[feats[n][k] for k in keys] for n in names])
    keep = [j for j, k in enumerate(keys) if M[:, j].std() > 0]
    keys = [keys[j] for j in keep]
    M = M[:, keep]

    X = np.array([[coords[n][0], coords[n][1]] for n in names])
    xm, xs = X.mean(0), X.std(0)
    dm, ds = M.mean(0), M.std(0)
    Z = (X - xm) / xs
    D = (M - dm) / ds

    A = np.column_stack([np.ones(len(Z)), Z])
    coef = ridge(A, D)                        # position -> descriptor targets
    pred = A @ coef
    E = np.column_stack([np.ones(len(D)), D])  # descriptor -> axis (interpretation)

    Dc = D - D.mean(0)
    Dn = np.sqrt((Dc ** 2).sum(0))

    def stats(z):
        zc = z - z.mean()
        return np.abs(Dc.T @ zc / (Dn * np.sqrt((zc ** 2).sum())))

    rng = np.random.default_rng(SEED)
    axes, report = [], []
    for a, name in enumerate(("dim1", "dim2")):
        corr = np.array([np.corrcoef(M[:, j], X[:, a])[0, 1] for j in range(len(keys))])
        c = ridge(E, Z[:, a])[1:]
        obs = stats(Z[:, a]).max()
        null = np.array([stats(rng.permutation(Z[:, a])).max() for _ in range(N_PERM)])
        p = (1 + int((null >= obs).sum())) / (N_PERM + 1)
        order = np.argsort(-np.abs(c))
        top = [order[0]] + ([order[1]] if abs(c[order[1]]) >= 0.5 * abs(c[order[0]]) else [])
        axes.append({
            "name": name,
            "label": word(keys[order[0]], c[order[0]]),
            "detail": ", ".join(word(keys[j], c[j]) for j in top),
            "coef": [round(float(v), 5) for v in c],
            "r": [round(float(v), 5) for v in corr],
            "stat": round(float(obs), 4),
            "p": round(float(p), 4),
        })
        report.append(corr)

    lines = ["Property fitting: correlation of acoustic descriptors with MDS axes",
             f"n = {len(names)}",
             f"all stimuli measured at the reference pitch (f0 = {f0_ref:.1f} Hz), "
             "so f0 and inharmonicity have no variance and are dropped", ""]
    header = f"{'descriptor':<20}{'r(dim1)':>10}{'r(dim2)':>10}{'R (both)':>11}"
    lines.append(header)
    lines.append("-" * len(header))
    for j, k in enumerate(keys):
        r1, r2 = report[0][j], report[1][j]
        R = np.corrcoef(M[:, j], pred[:, j])[0, 1]
        lines.append(f"{k:<20}{r1:>10.2f}{r2:>10.2f}{R:>11.2f}")

    lines += ["", "Best single-axis explanations:"]
    for ax, corr in zip(("dim1", "dim2"), report):
        best = np.argsort(-np.abs(corr))[:3]
        lines.append(f"  {ax}: " + ", ".join(f"{keys[j]} (r={corr[j]:+.2f})" for j in best))

    lines += ["", f"Axis models (ridge, lambda={RIDGE:g}, {N_PERM} permutations):"]
    for ax in axes:
        lines.append(f"  {ax['name']}: {ax['detail']} | max|r| = {ax['stat']:.2f}, p = {ax['p']:.3f}")

    model = {
        "built_from": hashlib.sha1(CSV_IN.read_bytes()).hexdigest()[:12],
        "n": len(names),
        "f0_ref": round(f0_ref, 3),
        "hop_ms": round(float(raw[names[0]]["hop_ms"]), 4),
        "features": keys,
        "centre": [round(float(v), 5) for v in dm],
        "scale": [round(float(v), 5) for v in ds],
        "lo": [round(float(v), 5) for v in M.min(0)],
        "hi": [round(float(v), 5) for v in M.max(0)],
        "x_mean": round(float(xm[0]), 5), "x_sd": round(float(xs[0]), 5),
        "y_mean": round(float(xm[1]), 5), "y_sd": round(float(xs[1]), 5),
        "synth": {"c0": [round(float(v), 5) for v in coef[0]],
                  "bx": [round(float(v), 5) for v in coef[1]],
                  "by": [round(float(v), 5) for v in coef[2]]},
        "axes": axes,
        "anchors": [{"name": n, "x": round(coords[n][0], 5), "y": round(coords[n][1], 5)} for n in names],
    }

    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name"] + keys + ["dim1", "dim2"])
        for i, n in enumerate(names):
            w.writerow([n] + [round(float(x), 5) for x in M[i]] + [round(coords[n][0], 5), round(coords[n][1], 5)])
    OUT_TXT.write_text("\n".join(lines) + "\n")
    OUT_JSON.write_text(json.dumps(model, indent=1) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {OUT_CSV}, {OUT_TXT} and {OUT_JSON}")


if __name__ == "__main__":
    main()
