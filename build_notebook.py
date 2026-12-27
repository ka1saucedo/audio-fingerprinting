"""Builds and executes audio_fingerprinting_demo.ipynb (helper, not part of the algorithm)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Audio Fingerprinting with a Hash-Table Inverted Index
**COMPSCI X404.1 Course Project · Kai Saucedo**

Goal: identify a song from a short, noisy clip among many tracks **without comparing the clip against every song**.

Pipeline: `waveform → spectrogram → constellation of peaks → peak-pair hashes (f1, f2, Δt) → hash map  hash → [(song_id, offset)] → vote on time offsets`

The source code lives in the `fingerprint/` package (plain `.py` files); this notebook demonstrates it step by step.""")

code("""%matplotlib inline
import numpy as np, matplotlib.pyplot as plt, time
from collections import Counter
from IPython.display import Audio, display
from fingerprint import *
from fingerprint.spectrogram import frames_to_seconds, bin_to_hz
from plot_style import apply_style, INDEX_C, BRUTE_C, ACCENT_C
apply_style()""")

md("""## 1. A song library
To avoid copyrighted audio, `fingerprint/synth.py` generates songs: each one has its own random key, scale, tempo, melody, bass, chords and drums. Many songs share keys and notes, so single peaks collide across songs. That keeps the matching problem honest.""")
code("""songs, names = make_library(100, duration=30.0)
print(len(songs), "songs,", len(songs[0]) / SAMPLE_RATE, "seconds each at", SAMPLE_RATE, "Hz")
display(Audio(songs[3][: SAMPLE_RATE * 8], rate=SAMPLE_RATE))""")

md("""## 2. Spectrogram (STFT)
Slice the signal into overlapping 1024-sample frames (hop 256 = 32 ms), apply a Hann window, FFT each frame.
**Time** O(T · n log n) for T frames of size n. **Space** O(T · n).""")
code("""seg = songs[3][: SAMPLE_RATE * 6]
spec = spectrogram(seg)
print("spectrogram shape (frames x bins):", spec.shape)
plt.figure(figsize=(10, 3.5))
plt.imshow(spec[:, :300].T, origin="lower", aspect="auto", cmap="magma",
           extent=[0, frames_to_seconds(spec.shape[0]), 0, bin_to_hz(300)], vmin=np.percentile(spec, 40))
plt.grid(False); plt.xlabel("Time (s)"); plt.ylabel("Hz"); plt.title("Spectrogram"); plt.show()""")

md("""## 3. Constellation map
Keep a cell only if it is the maximum of its 11-frame × 21-bin neighborhood and at least 10 dB above the median. **Time** O(T · F) (separable running-max filter).""")
code("""peaks = find_peaks(spec)
print(f"{len(peaks)} peaks kept out of {spec.size:,} cells ({100 * len(peaks) / spec.size:.2f}%)")
v = peaks[peaks[:, 1] < 300]
plt.figure(figsize=(10, 3.5))
plt.scatter(frames_to_seconds(v[:, 0]), bin_to_hz(v[:, 1]), s=12, color=INDEX_C)
plt.xlabel("Time (s)"); plt.ylabel("Hz"); plt.title("Constellation map"); plt.show()""")

md("""## 4. Peak-pair hashes
Each anchor peak is paired with up to 10 later peaks in its *target zone* (4 to 100 frames ahead, within ±120 bins).
The pair becomes one 26-bit integer: `f1 (9 bits) | f2 (9 bits) | Δt (8 bits)`.
Because it stores the **gap** Δt rather than absolute time, the same hash appears wherever the clip starts.
**Time/Space** O(P · fan_out).""")
code("""hashes = generate_hashes(peaks)
print(len(hashes), "hashes from", len(peaks), "peaks")
for h, t in hashes[:5]:
    f1, f2, dt = unpack_hash(h)
    print(f"hash {h:>9d} = (f1={f1:3d} [{bin_to_hz(f1):6.0f} Hz], f2={f2:3d} [{bin_to_hz(f2):6.0f} Hz], dt={dt:3d} frames) at anchor frame {t}")""")

md("""## 5. The data structure: a hash table used as an inverted index
`fingerprint/hash_table.py` is a from-scratch **separate-chaining** hash table with Fibonacci hashing and doubling when the load factor passes 0.75.
It maps each fingerprint hash to a *posting list* of `(song_id, anchor_frame)`, just like a search engine maps a word to the documents that contain it.""")
code("""t = ChainedHashTable(capacity=8)
for i, (h, frame) in enumerate(hashes[:2000]):
    t.append(h, (3, frame))
print("distinct keys:", len(t), "| postings:", t.n_values, "| load factor:", round(t.load_factor, 3),
      "| longest chain:", t.longest_chain())
h0 = hashes[0][0]
print("lookup", h0, "->", t.get(h0))""")

md("""## 6. Build the index and identify clips
**Matching by offset voting.** If the clip starts at frame *k* of song *S*, every true match satisfies `t_song − t_clip = k`. Coincidental matches scatter over random offsets, so we count votes per `(song_id, offset)` and the tallest bar wins.""")
code("""idx = FingerprintIndex()            # backend="custom" uses our ChainedHashTable instead of dict
t0 = time.perf_counter()
for s, n in zip(songs, names):
    idx.add_song(s, n)
print(f"built in {time.perf_counter() - t0:.1f}s:", idx.stats())""")
code("""rng = np.random.default_rng(7)
true_id, start = 42, 17.3
clip = add_noise(cut_clip(songs[true_id], start, 5.0), snr_db=0, rng=rng)   # noise as loud as the music
display(Audio(clip, rate=SAMPLE_RATE))
match, votes = idx.query(clip, return_votes=True)
print("truth :", names[true_id], f"@ {start:.2f}s")
print("answer:", match)""")
code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
wrong = max((s for s in range(len(songs)) if s != true_id),
            key=lambda s: max([c for (s2, o), c in votes.items() if s2 == s] or [0]))
for ax, sid, c, title in [(axes[0], true_id, ACCENT_C, "correct song"), (axes[1], wrong, BRUTE_C, "best wrong song")]:
    offs = {o: v for (s2, o), v in votes.items() if s2 == sid}
    ax.bar(frames_to_seconds(np.array(list(offs))), list(offs.values()), width=0.08, color=c)
    ax.set_title(f"{names[sid]} ({title})"); ax.set_xlabel("offset (s)"); ax.set_ylabel("votes")
    ax.set_ylim(0, match.score * 1.15)
plt.tight_layout(); plt.show()""")

md("""## 7. Robustness: noise, phone simulation, unknown songs""")
code("""def accuracy(make_clip, trials=40):
    ok = 0
    for _ in range(trials):
        sid = int(rng.integers(len(songs)))
        m = idx.query(make_clip(cut_clip(songs[sid], rng.uniform(0, 25), 5.0)))
        ok += m is not None and m.song_id == sid
    return ok / trials

for snr in [10, 0, -10, -15]:
    print(f"white noise {snr:>4} dB : {accuracy(lambda c: add_noise(c, snr, rng)):.0%}")
print(f"phone + echo + 0 dB : {accuracy(lambda c: phone_recording(c, 0, rng)):.0%}")

stranger, _ = make_library(1, base_seed=987654)
m = idx.query(cut_clip(stranger[0], 5, 5))
print(f"song NOT in database -> best score {m.score} of {m.n_query_hashes} hashes ({m.confidence:.1%}), so we can reject it with a threshold")""")

md("""## 8. Baseline: brute-force sliding comparison
`BruteForceMatcher` uses the **same peaks**, but slides the clip across every song at every offset and counts aligned peaks. **Time** O(N · L · Pq): linear in the size of the library.""")
code("""bf = BruteForceMatcher()
for s, n in zip(songs, names):
    bf.add_song(s, n)
t0 = time.perf_counter(); b = bf.query(clip); tb = time.perf_counter() - t0
t0 = time.perf_counter(); m = idx.query(clip); ti = time.perf_counter() - t0
print(f"brute force: {b['name']} @ {b['offset_seconds']:.2f}s in {1000 * tb:.1f} ms")
print(f"hash index : {m.name} @ {m.offset_seconds:.2f}s in {1000 * ti:.1f} ms  ->  {tb / ti:.1f}x faster with {len(songs)} songs")""")

md("""## 9. Scaling benchmark
Full results come from `python benchmark.py` (10 → 400 songs). Brute force grows linearly with the library; the index stays nearly flat.""")
code("""import json
from IPython.display import Image
r = json.load(open("results/benchmark.json"))
print(f"{'songs':>6} {'index ms':>9} {'brute ms':>9} {'speedup':>8}")
for row in r["scaling"]:
    print(f"{row['n_songs']:>6} {row['index_query_ms']:>9.1f} {row['brute_query_ms']:>9.1f} {row['brute_query_ms'] / row['index_query_ms']:>7.1f}x")
display(Image("figures/bench_query_time.png", width=700))
display(Image("figures/bench_accuracy_snr.png", width=700))""")

md("## 10. Randomized tests")
code("""import tests.test_fingerprint as T
for name in [n for n in dir(T) if n.startswith("test_")]:
    getattr(T, name)(); print("PASS", name)""")

md("""## Complexity summary
| Step | Time | Space |
|---|---|---|
| Spectrogram (T frames, n-point FFT) | O(T · n log n) | O(T · n) |
| Peak picking | O(T · F) | O(T · F) |
| Hash generation (P peaks, fan-out k) | O(P · k) | O(P · k) |
| Insert a song (H hashes) | O(H) average | O(H) |
| **Query (Hq hashes, C candidate postings)** | **O(Hq + C)** average, independent of library length | O(C) |
| Brute force query (N songs × L frames × Pq peaks) | O(N · L · Pq) | O(L · Pq) |
| Whole index | n/a | O(total hashes) ≈ 10 × peaks per song × N |""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
nbf.write(nb, "audio_fingerprinting_demo.ipynb")
print("notebook written")
