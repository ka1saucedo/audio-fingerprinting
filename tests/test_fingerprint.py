"""Randomized tests. Run with:  python -m pytest -q tests/   (or: python tests/test_fingerprint.py)"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fingerprint import (ChainedHashTable, FingerprintIndex, BruteForceMatcher, make_library,
                         pack_hash, unpack_hash, cut_clip, add_noise, find_peaks, spectrogram,
                         generate_hashes)
from fingerprint.hashing import MAX_DT, MIN_DT, FAN_OUT
from fingerprint.spectrogram import SAMPLE_RATE, HOP

_LIB = {}


def _library(n=12):
    if n not in _LIB:
        songs, names = make_library(n, duration=20.0, base_seed=7)
        idx, bf = FingerprintIndex(), BruteForceMatcher()
        for s, nm in zip(songs, names):
            idx.add_song(s, nm)
            bf.add_song(s, nm)
        _LIB[n] = (songs, idx, bf)
    return _LIB[n]


def test_pack_unpack_roundtrip_random():
    rng = random.Random(1)
    for _ in range(10_000):
        f1, f2, dt = rng.randrange(512), rng.randrange(512), rng.randrange(256)
        assert unpack_hash(pack_hash(f1, f2, dt)) == (f1, f2, dt)


def test_hash_table_matches_dict_random():
    """Insert random keys into both our table and a dict-of-lists; contents must agree."""
    rng = random.Random(2)
    table, ref = ChainedHashTable(capacity=4), {}
    for _ in range(50_000):
        k = rng.randrange(1 << 26) if rng.random() < 0.7 else rng.randrange(200)  # force repeats
        v = rng.random()
        table.append(k, v)
        ref.setdefault(k, []).append(v)
    assert len(table) == len(ref)
    assert table.n_values == sum(len(v) for v in ref.values())
    assert table.load_factor <= ChainedHashTable.MAX_LOAD
    for k, vals in ref.items():
        assert table.get(k) == vals
    for _ in range(1000):
        k = rng.randrange(1 << 27, 1 << 28)   # keys never inserted
        assert table.get(k) == () and k not in table


def test_peaks_are_local_maxima():
    songs, _, _ = _library()
    spec = spectrogram(songs[0][: SAMPLE_RATE * 5])
    peaks = find_peaks(spec)
    assert len(peaks) > 0
    assert np.all(np.diff(peaks[:, 0]) >= 0)          # sorted by frame
    for t, f in peaks[:: max(1, len(peaks) // 50)]:
        window = spec[max(0, t - 5): t + 6, max(0, f - 10): f + 11]
        assert spec[t, f] == window.max()


def test_hash_constraints():
    songs, _, _ = _library()
    peaks = find_peaks(spectrogram(songs[1]))
    hashes = generate_hashes(peaks)
    per_anchor = {}
    for h, t in hashes:
        f1, f2, dt = unpack_hash(h)
        assert MIN_DT <= dt <= MAX_DT
        per_anchor[(t, f1)] = per_anchor.get((t, f1), 0) + 1
    assert max(per_anchor.values()) <= FAN_OUT


def test_exact_clips_identified_with_correct_offset():
    """Random clean clips (frame-aligned) must return the right song and exact offset."""
    songs, idx, _ = _library()
    rng = np.random.default_rng(3)
    for _ in range(25):
        sid = int(rng.integers(len(songs)))
        start_frame = int(rng.integers(0, (15 * SAMPLE_RATE) // HOP))
        clip = songs[sid][start_frame * HOP: start_frame * HOP + 4 * SAMPLE_RATE]
        m = idx.query(clip)
        assert m.song_id == sid
        assert m.offset_frames == start_frame


def test_noisy_unaligned_clips_random():
    songs, idx, _ = _library()
    rng = np.random.default_rng(4)
    correct = 0
    for _ in range(30):
        sid = int(rng.integers(len(songs)))
        clip = add_noise(cut_clip(songs[sid], rng.uniform(0, 14), 5.0), snr_db=0, rng=rng)
        m = idx.query(clip)
        correct += m is not None and m.song_id == sid
    assert correct >= 28   # >= 93% at 0 dB SNR


def test_custom_backend_agrees_with_dict_backend():
    songs, idx_dict, _ = _library()
    idx_custom = FingerprintIndex(backend="custom")
    for s in songs:
        idx_custom.add_song(s)
    assert idx_custom.stats()["distinct_hashes"] == idx_dict.stats()["distinct_hashes"]
    rng = np.random.default_rng(5)
    for _ in range(10):
        sid = int(rng.integers(len(songs)))
        clip = add_noise(cut_clip(songs[sid], rng.uniform(0, 14), 4.0), 5, rng)
        a, b = idx_dict.query(clip), idx_custom.query(clip)
        assert (a.song_id, a.offset_frames, a.score) == (b.song_id, b.offset_frames, b.score)


def test_brute_force_agrees_on_clean_clips():
    songs, idx, bf = _library()
    rng = np.random.default_rng(6)
    for _ in range(10):
        sid = int(rng.integers(len(songs)))
        clip = cut_clip(songs[sid], rng.uniform(0, 14), 5.0)
        assert bf.query(clip)["song_id"] == idx.query(clip).song_id == sid


def test_unknown_audio_gets_low_confidence():
    """A song NOT in the database should not produce a strong match."""
    songs, idx, _ = _library()
    stranger, _ = make_library(1, duration=20.0, base_seed=999_999)
    rng = np.random.default_rng(7)
    known = idx.query(cut_clip(songs[0], 3.0, 5.0)).score
    for _ in range(5):
        m = idx.query(cut_clip(stranger[0], rng.uniform(0, 14), 5.0))
        assert m is None or m.score < 0.1 * known


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"All {len(tests)} tests passed.")
