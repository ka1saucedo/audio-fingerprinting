"""End-to-end demo (good for screen-recording).

    python demo.py                       # synthetic library of 100 songs
    python demo.py --songs 200           # bigger library
    python demo.py --wav-dir my_music/   # use your own WAV files as the database
                   --query clip.wav      # ...and identify a WAV clip against them

With no --query, the demo cuts random clips from the library, degrades them
(noise / phone simulation), and asks both matchers to identify them.
"""
import argparse
import glob
import os
import time

import numpy as np

from fingerprint import (FingerprintIndex, BruteForceMatcher, make_library, load_wav, cut_clip,
                         add_noise, phone_recording, save_wav)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=100)
    ap.add_argument("--wav-dir")
    ap.add_argument("--query")
    ap.add_argument("--save-clips", action="store_true", help="write demo clips to clips/ so you can play them")
    args = ap.parse_args()

    if args.wav_dir:
        paths = sorted(glob.glob(os.path.join(args.wav_dir, "*.wav")))
        songs = [load_wav(p) for p in paths]
        names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    else:
        print(f"Generating {args.songs} synthetic songs (30 s each) ...")
        songs, names = make_library(args.songs)

    print("Building hash-table index and brute-force baseline ...")
    idx, bf = FingerprintIndex(), BruteForceMatcher()
    t = time.perf_counter()
    for s, n in zip(songs, names):
        idx.add_song(s, n)
    t_idx = time.perf_counter() - t
    t = time.perf_counter()
    for s, n in zip(songs, names):
        bf.add_song(s, n)
    t_bf = time.perf_counter() - t
    st = idx.stats()
    print(f"  index: {st['songs']} songs, {st['postings']:,} postings, {st['distinct_hashes']:,} distinct hashes "
          f"({st['avg_postings_per_hash']:.2f} postings/hash), built in {t_idx:.1f}s")
    print(f"  brute: {len(bf.maps)} peak maps, built in {t_bf:.1f}s\n")

    if args.query:
        clip = load_wav(args.query)
        tests = [(args.query, None, None, clip)]
    else:
        rng = np.random.default_rng(2026)
        tests = []
        for label, deg in [("clean", lambda c: c),
                           ("noisy 0 dB", lambda c: add_noise(c, 0, rng)),
                           ("very noisy -10 dB", lambda c: add_noise(c, -10, rng)),
                           ("phone in a cafe", lambda c: phone_recording(c, 0, rng))]:
            sid = int(rng.integers(len(songs)))
            start = float(rng.uniform(0, len(songs[sid]) / 8000 - 6))
            tests.append((label, sid, start, deg(cut_clip(songs[sid], start, 5.0))))

    if args.save_clips:
        os.makedirs("clips", exist_ok=True)
    for label, sid, start, clip in tests:
        print("=" * 72)
        if sid is not None:
            print(f"Query: {label:18s} truth = {names[sid]} @ {start:.2f}s")
        else:
            print(f"Query: {label}")
        if args.save_clips:
            save_wav(os.path.join("clips", label.replace(" ", "_") + ".wav"), clip)
        t = time.perf_counter(); m = idx.query(clip); ti = 1000 * (time.perf_counter() - t)
        t = time.perf_counter(); b = bf.query(clip); tb = 1000 * (time.perf_counter() - t)
        if m:
            ok = "" if sid is None else ("  CORRECT" if m.song_id == sid else "  WRONG")
            print(f"  hash index : {m.name} @ {m.offset_seconds:.2f}s  "
                  f"({m.score} of {m.n_query_hashes} hashes agree)  {ti:6.1f} ms{ok}")
        else:
            print(f"  hash index : no match  {ti:6.1f} ms")
        if b:
            ok = "" if sid is None else ("  CORRECT" if b["song_id"] == sid else "  WRONG")
            print(f"  brute force: {b['name']} @ {b['offset_seconds']:.2f}s  "
                  f"({b['score']} of {b['n_query_peaks']} peaks align)   {tb:6.1f} ms{ok}")
    print("=" * 72)


if __name__ == "__main__":
    main()
