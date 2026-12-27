"""Benchmarks: hash index vs brute force.  Run:  python benchmark.py

Writes results/benchmark.json and figures/bench_*.png
  1. Query time vs database size (the headline result)
  2. Accuracy vs noise level (SNR)
  3. Accuracy vs clip length
  4. Built-in dict vs our ChainedHashTable
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fingerprint import (FingerprintIndex, BruteForceMatcher, make_library, cut_clip,
                         add_noise, phone_recording)
from plot_style import apply_style, INDEX_C, BRUTE_C, ACCENT_C, MUTED_C

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
apply_style()

SIZES = [10, 25, 50, 100, 200, 400]
SONG_SEC, CLIP_SEC = 30.0, 5.0
N_QUERIES = 20
rng = np.random.default_rng(42)


def timed(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - t


def run_scaling(songs, names):
    rows = []
    for n in SIZES:
        idx, bf = FingerprintIndex(backend="custom"), BruteForceMatcher()
        _, t_build_idx = timed(lambda: [idx.add_song(s, nm) for s, nm in zip(songs[:n], names[:n])])
        _, t_build_bf = timed(lambda: [bf.add_song(s, nm) for s, nm in zip(songs[:n], names[:n])])
        ti, tb, ok_i, ok_b, cand = [], [], 0, 0, []
        for _ in range(N_QUERIES):
            sid = int(rng.integers(n))
            clip = add_noise(cut_clip(songs[sid], rng.uniform(0, SONG_SEC - CLIP_SEC), CLIP_SEC), 5, rng)
            m, t1 = timed(idx.query, clip)
            b, t2 = timed(bf.query, clip)
            ti.append(t1); tb.append(t2)
            ok_i += m is not None and m.song_id == sid
            ok_b += b is not None and b["song_id"] == sid
            cand.append(m.n_candidates if m else 0)
        st = idx.stats()
        row = dict(n_songs=n, hours=n * SONG_SEC / 3600,
                   index_query_ms=1000 * float(np.median(ti)), brute_query_ms=1000 * float(np.median(tb)),
                   index_acc=ok_i / N_QUERIES, brute_acc=ok_b / N_QUERIES,
                   index_build_s=t_build_idx, brute_build_s=t_build_bf,
                   postings=st["postings"], distinct_hashes=st["distinct_hashes"],
                   avg_postings_per_hash=st["avg_postings_per_hash"],
                   median_candidates=float(np.median(cand)),
                   brute_bytes=sum(m.nbytes for m in bf.maps))
        rows.append(row)
        print(f"N={n:4d}  index {row['index_query_ms']:7.1f} ms  brute {row['brute_query_ms']:8.1f} ms  "
              f"speedup {row['brute_query_ms'] / row['index_query_ms']:5.1f}x  "
              f"acc {row['index_acc']:.2f}/{row['brute_acc']:.2f}  postings {row['postings']}")
    return rows


def run_noise(songs, names, n=100):
    idx, bf = FingerprintIndex(), BruteForceMatcher()
    for s, nm in zip(songs[:n], names[:n]):
        idx.add_song(s, nm); bf.add_song(s, nm)
    snrs = [10, 5, 0, -5, -10, -15, -20]
    rows = []
    for snr in snrs:
        ok_i = ok_b = 0
        for _ in range(N_QUERIES * 2):
            sid = int(rng.integers(n))
            clip = add_noise(cut_clip(songs[sid], rng.uniform(0, SONG_SEC - CLIP_SEC), CLIP_SEC), snr, rng)
            m, b = idx.query(clip), bf.query(clip)
            ok_i += m is not None and m.song_id == sid
            ok_b += b is not None and b["song_id"] == sid
        rows.append(dict(snr=snr, index_acc=ok_i / (2 * N_QUERIES), brute_acc=ok_b / (2 * N_QUERIES)))
        print(f"SNR {snr:4d} dB  index {rows[-1]['index_acc']:.2f}  brute {rows[-1]['brute_acc']:.2f}")
    # phone simulation
    ok = 0
    for _ in range(N_QUERIES * 2):
        sid = int(rng.integers(n))
        clip = phone_recording(cut_clip(songs[sid], rng.uniform(0, SONG_SEC - CLIP_SEC), CLIP_SEC), 0, rng)
        m = idx.query(clip)
        ok += m is not None and m.song_id == sid
    phone = ok / (2 * N_QUERIES)
    print(f"phone simulation (band-pass + echo + 0 dB noise): index {phone:.2f}")

    lengths = [1, 2, 3, 5, 8]
    len_rows = []
    for L in lengths:
        ok = 0
        for _ in range(N_QUERIES * 2):
            sid = int(rng.integers(n))
            clip = add_noise(cut_clip(songs[sid], rng.uniform(0, SONG_SEC - L), L), -10, rng)
            m = idx.query(clip)
            ok += m is not None and m.song_id == sid
        len_rows.append(dict(clip_sec=L, index_acc=ok / (2 * N_QUERIES)))
        print(f"clip {L}s @ -10 dB  index {len_rows[-1]['index_acc']:.2f}")
    return rows, phone, len_rows


def run_backends(songs, n=50):
    out = {}
    for backend in ("dict", "custom"):
        idx = FingerprintIndex(backend=backend)
        _, tb = timed(lambda: [idx.add_song(s) for s in songs[:n]])
        times = []
        for _ in range(N_QUERIES):
            sid = int(rng.integers(n))
            clip = add_noise(cut_clip(songs[sid], rng.uniform(0, 25), 5), 5, rng)
            _, t = timed(idx.query, clip)
            times.append(t)
        out[backend] = dict(build_s=tb, query_ms=1000 * float(np.median(times)))
        if backend == "custom":
            out[backend].update(load_factor=idx.table.load_factor, longest_chain=idx.table.longest_chain(),
                                buckets=idx.table._cap)
        print(backend, out[backend])
    return out


def plot_all(scaling, noise, phone, lens):
    n = [r["n_songs"] for r in scaling]
    hrs = [r["hours"] for r in scaling]
    # 1. query time vs DB size
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(n, [r["brute_query_ms"] for r in scaling], "o-", color=BRUTE_C, label="Brute-force sliding")
    ax.plot(n, [r["index_query_ms"] for r in scaling], "o-", color=INDEX_C, label="Hash-table index")
    for r in (scaling[-1],):
        ax.annotate(f"{r['brute_query_ms']:.0f} ms", (r["n_songs"], r["brute_query_ms"]),
                    textcoords="offset points", xytext=(-10, 8), ha="right", color=BRUTE_C)
        ax.annotate(f"{r['index_query_ms']:.0f} ms", (r["n_songs"], r["index_query_ms"]),
                    textcoords="offset points", xytext=(-10, 10), ha="right", color=INDEX_C)
    ax.set_xlabel("Songs in database (30 s each)")
    ax.set_ylabel("Median query time (ms)")
    ax.set_title("Query time vs. database size (5 s clip, 5 dB SNR)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bench_query_time.png"), dpi=200); plt.close(fig)

    # 1b. log-log
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.loglog(n, [r["brute_query_ms"] for r in scaling], "o-", color=BRUTE_C, label="Brute force  ~ O(N)")
    ax.loglog(n, [r["index_query_ms"] for r in scaling], "o-", color=INDEX_C, label="Hash index  ~ nearly flat")
    ax.set_xlabel("Songs in database (log)"); ax.set_ylabel("Median query time, ms (log)")
    ax.set_title("Same data, log-log axes: slope 1 = linear growth")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bench_query_time_loglog.png"), dpi=200); plt.close(fig)

    # 2. accuracy vs SNR
    fig, ax = plt.subplots(figsize=(8, 4.6))
    s = [r["snr"] for r in noise]
    ax.plot(s, [100 * r["brute_acc"] for r in noise], "o-", color=BRUTE_C, label="Brute force")
    ax.plot(s, [100 * r["index_acc"] for r in noise], "o-", color=INDEX_C, label="Hash index")
    ax.axvline(0, color=MUTED_C, lw=1, ls="--")
    ax.text(0.3, 8, "noise as loud\nas the music", color=MUTED_C, fontsize=10)
    ax.invert_xaxis(); ax.set_ylim(0, 105)
    ax.set_xlabel("Signal-to-noise ratio (dB)  ->  noisier"); ax.set_ylabel("Correct song (%)")
    ax.set_title("Accuracy vs. background noise (100 songs, 5 s clips)")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bench_accuracy_snr.png"), dpi=200); plt.close(fig)

    # 3. accuracy vs clip length
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar([str(r["clip_sec"]) for r in lens], [100 * r["index_acc"] for r in lens], color=INDEX_C, width=0.6)
    for i, r in enumerate(lens):
        ax.text(i, 100 * r["index_acc"] + 2, f"{100 * r['index_acc']:.0f}%", ha="center")
    ax.set_ylim(0, 110); ax.set_xlabel("Clip length (seconds)"); ax.set_ylabel("Correct song (%)")
    ax.set_title("Longer clips = more hashes = more votes  (-10 dB SNR)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bench_accuracy_length.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    print("Generating song library ...")
    songs, names = make_library(max(SIZES), duration=SONG_SEC)
    scaling = run_scaling(songs, names)
    noise, phone, lens = run_noise(songs, names)
    backends = run_backends(songs)
    plot_all(scaling, noise, phone, lens)
    with open(os.path.join(RES, "benchmark.json"), "w") as f:
        json.dump(dict(scaling=scaling, noise=noise, phone_sim_acc=phone, clip_length=lens,
                       backends=backends), f, indent=2)
    print("Saved results/benchmark.json and figures/bench_*.png")
