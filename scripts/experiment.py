#!/usr/bin/env python3
"""Pairwise dissimilarity rating experiment.

    sound 1  ->  1 s silence  ->  sound 2  ->  rate dissimilarity 0-9

Keys: 0-9 = rating, f = replay sound 1, j = replay sound 2, b = pause/resume.
"""
import csv
import os
import random
import select
import sys
import termios
import time
import tty
from itertools import combinations
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

STIM_DIR = Path("analysis")
OUT_CSV = Path("dissimilarity_ratings.csv")
ISI = 1.0          # seconds of silence between the two sounds
SEED = 42          # add some *flavor*

fd = sys.stdin.fileno()


class Player:
    """
	One output stream for the whole run. It turns out this is a lot more
	reliable and less prone to some weird stuff happening during the experiment.
	"""

    def __init__(self, samplerate):
        self.clip = np.zeros(0, dtype="float32")
        self.pos = 0
        self.stream = sd.OutputStream(samplerate=samplerate, channels=1,
                                      dtype="float32", callback=self._callback)
        self.stream.start()

    def _callback(self, outdata, frames, time_info, status):
        n = max(0, min(frames, len(self.clip) - self.pos))
        outdata[:n, 0] = self.clip[self.pos:self.pos + n]
        outdata[n:, 0] = 0                      
        self.pos += n

    def play(self, clip):
        self.clip = clip                        
        self.pos = 0

    def silence(self):
        self.clip = np.zeros(0, dtype="float32")
        self.pos = 0

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


def getkey(timeout=0.02):
    if select.select([fd], [], [], timeout)[0]:
        key = os.read(fd, 1).decode(errors="ignore").lower()
        return key or None
    return None


def wait_for(prompt, keys):
    print(prompt, end="", flush=True)
    while True:
        key = getkey(0.05)
        if key is not None and key in keys:
            return key


def run_trial(a, b, clips, player, sr):
    """Play one pair and return the 0-9 rating."""

    def start(clip):
        player.play(clip)
        return time.monotonic() + len(clip) / sr

    def pause():
        player.silence()
        wait_for("\n  paused - press b to continue ", "b")
        print("\r" + " " * 45 + "\r", end="", flush=True)

    def present(clip):
        """Play a sound (or the silent gap) to the end; keys act while it plays."""
        end = start(clip)
        while time.monotonic() < end:
            key = getkey()
            if key == "b":
                pause()
                end = start(clip)
            elif key == "f":
                end = start(clips[a])
            elif key == "j":
                end = start(clips[b])

    present(clips[a])
    present(np.zeros(int(ISI * sr), dtype="float32"))
    present(clips[b])
    player.silence()

    while True:
        print(f"  Sound A vs. Sound B   dissimilarity 0-9  [f/j replay, b pause]: ",
              end="", flush=True)
        while True:
            key = getkey(0.05)
            if key is not None and key.isdigit():
                print(key)
                return int(key)
            if key == "b":
                pause()
                break                 # reprint the rating prompt
            if key == "f":
                present(clips[a])
            if key == "j":
                present(clips[b])


def main():
    clips = {}
    for path in sorted(STIM_DIR.glob("*.wav")):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        clips[path.stem.replace("_resynth", "")] = x.mean(axis=1)
    names = sorted(clips)

    pairs = list(combinations(names, 2))
    random.Random(SEED).shuffle(pairs)
    print(f"{len(names)} sounds -> {len(pairs)} pairs, "
          f"about {len(pairs) * (len(next(iter(clips.values()))) / sr + ISI + 5) / 60:.0f} min")

    player = Player(sr)

    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        wait_for("Press space to start", " ")
        print()
        with open(OUT_CSV, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["trial", "sound_a", "sound_b", "rating"])
            for i, (a, b) in enumerate(pairs, 1):
                print(f"[{i}/{len(pairs)}] Sound A vs Sound B")
                rating = run_trial(a, b, clips, player, sr)
                out.writerow([i, a, b, rating])
                f.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)   # restore the shell first
        player.close()

    print(f"\nDone. Ratings written to {OUT_CSV}")


if __name__ == "__main__":
    main()
