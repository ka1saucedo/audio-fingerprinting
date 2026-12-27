"""Procedurally generated "songs" so the project needs no copyrighted audio.

Each song gets its own random key, scale, tempo, melody, bass line, chord
pattern and drum pattern, rendered as additive synthesis (sine harmonics with
decay envelopes) plus filtered-noise percussion. They sound like simple
chiptune tracks and, importantly, share notes and keys with each other, which
makes the matching problem honest: single peaks collide across songs and
only the (f1, f2, dt) + offset-voting scheme separates them.
"""
import numpy as np

from .spectrogram import SAMPLE_RATE

SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "pentatonic": [0, 2, 4, 7, 9],
    "blues": [0, 3, 5, 6, 7, 10],
}


def _midi_to_hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def _tone(freq, dur, sr, rng, n_harm=4, decay=3.0):
    t = np.arange(int(dur * sr)) / sr
    wave = np.zeros_like(t)
    for k in range(1, n_harm + 1):
        if freq * k >= sr / 2:
            break
        wave += (0.6 ** (k - 1)) * np.sin(2 * np.pi * freq * k * t + rng.uniform(0, 2 * np.pi))
    env = np.exp(-decay * t) * np.minimum(1.0, t / 0.01)  # 10 ms attack
    return wave * env


def _add(buf, x, start):
    end = min(len(buf), start + len(x))
    if start < end:
        buf[start:end] += x[: end - start]


def make_song(seed, duration=30.0, sr=SAMPLE_RATE):
    """Render one synthetic song as a float32 array in [-1, 1]. O(duration*sr)."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    out = np.zeros(n)
    root = int(rng.integers(55, 67))                       # G3..F#4
    scale = SCALES[rng.choice(list(SCALES))]
    bpm = rng.uniform(80, 160)
    beat = 60.0 / bpm
    notes = [root + o + 12 * octv for octv in (0, 1) for o in scale]

    # melody: random walk over the scale with random rhythms
    t, idx = 0.0, int(rng.integers(len(notes)))
    while t < duration:
        dur = beat * rng.choice([0.5, 0.5, 1.0, 1.0, 1.5, 2.0])
        idx = int(np.clip(idx + rng.integers(-2, 3), 0, len(notes) - 1))
        if rng.random() > 0.12:  # occasional rest
            _add(out, 0.5 * _tone(_midi_to_hz(notes[idx]), dur * 1.2, sr, rng), int(t * sr))
        t += dur

    # bass: root/fifth every beat, one octave down
    t = 0.0
    while t < duration:
        m = root - 12 + (7 if rng.random() < 0.3 else 0)
        _add(out, 0.35 * _tone(_midi_to_hz(m), beat, sr, rng, n_harm=3, decay=4.0), int(t * sr))
        t += beat

    # chords: triad every bar
    t = 0.0
    while t < duration:
        deg = int(rng.integers(len(scale)))
        for step in (0, 2, 4):
            m = root + scale[(deg + step) % len(scale)] + 12 * ((deg + step) // len(scale))
            _add(out, 0.12 * _tone(_midi_to_hz(m), 4 * beat, sr, rng, n_harm=2, decay=0.8), int(t * sr))
        t += 4 * beat

    # drums: noise bursts on a random 8-step pattern
    pattern = rng.random(8) < 0.5
    pattern[0] = True
    t, step = 0.0, 0
    while t < duration:
        if pattern[step % 8]:
            L = int(0.05 * sr)
            burst = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.01 * sr))
            _add(out, 0.15 * burst, int(t * sr))
        t += beat / 2
        step += 1

    out /= np.max(np.abs(out)) + 1e-9
    return (0.9 * out).astype(np.float32)


def make_library(n_songs, duration=30.0, base_seed=1000):
    """Return (list_of_signals, list_of_names). O(n_songs * duration * sr)."""
    songs = [make_song(base_seed + i, duration) for i in range(n_songs)]
    names = [f"Track {i + 1:03d}" for i in range(n_songs)]
    return songs, names
