# Audio Fingerprinting

Identifies a song from a short, noisy clip, the way Shazam does, using a hash table I wrote from scratch in Python.

![Median query time against library size: brute force rises to 199 ms at 400 songs, the hash-table index to 20 ms](figures/bench_query_time.png)

With 400 songs in the library, a lookup takes about 20 ms. Comparing the clip against every song takes about 199 ms, so the index is about 10 times faster.

**The test songs are computer-generated.** `fingerprint/synth.py` creates each one with its own key, tempo, melody, bass, chords and drums, so no copyrighted music is used. The results below have not been measured on real recordings. You can try your own WAV files with the demo.

## How it works

1. **Spectrogram:** convert the audio into a map of which frequencies are loud at each moment.
2. **Peaks:** keep only the strongest local peaks, which are the points most likely to survive noise.
3. **Hashes:** pair nearby peaks and pack each pair (frequency 1, frequency 2, time gap) into one integer. The time gap is the same wherever the clip starts.
4. **Lookup:** find each hash in a hash table that maps it to every song and time where it occurs.
5. **Vote:** matches from the right song all agree on the same start time, so the song and start time with the most votes win.

![Matching hashes line up on one diagonal for the correct song and scatter for a wrong one](figures/fig5_match_scatter.png)

The hash table (`fingerprint/hash_table.py`) uses separate chaining and Fibonacci hashing, and doubles in size when it is more than 75% full. The baseline it is compared with uses the same peaks, but slides the clip across every song at every position.

## Run it

You need Python 3.

```bash
git clone https://github.com/ka1saucedo/audio-fingerprinting.git
cd audio-fingerprinting
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tests/test_fingerprint.py   # 9 tests, about 5 seconds
python demo.py                     # identify 4 clips among 100 songs, about 15 seconds
python benchmark.py                # rerun the benchmarks and charts, a few minutes
```

To identify a clip from your own music:

```bash
python demo.py --wav-dir my_wavs/ --query clip.wav
```

For a step-by-step walkthrough with plots and audio, open `audio_fingerprinting_demo.ipynb`.

## Results

### Speed

Median of 20 queries at each size, using 5-second clips with added noise (5 dB signal-to-noise ratio) and 30-second songs. The index uses my hash table (`backend="custom"`).

| Songs | Hash index | Brute force | Speedup |
|---:|---:|---:|---:|
| 10 | 6.9 ms | 9.2 ms | 1.3x |
| 25 | 6.5 ms | 14.6 ms | 2.2x |
| 50 | 7.2 ms | 26.3 ms | 3.7x |
| 100 | 9.7 ms | 52.3 ms | 5.4x |
| 200 | 13.9 ms | 105.9 ms | 7.6x |
| 400 | 19.7 ms | 198.5 ms | 10.1x |

Brute-force time grows in proportion to the library. Index time grows much more slowly, but it does grow, because common hashes point to more songs as the library gets larger. Timings are from one run on a Linux cloud machine (Python 3.13) and will vary on yours.

At 400 songs, both methods identified all 20 clips correctly.

### Accuracy

Measured with 100 songs and 40 clips per setting. Clips are 5 seconds long unless noted.

| Condition | Hash index | Brute force |
|---|---:|---:|
| Noise from 10 dB down to -10 dB | 100% | 100% |
| Noise at -15 dB | 57.5% | 75% |
| Noise at -20 dB | 2.5% | 10% |
| Simulated phone recording (echo, narrow band, 0 dB noise) | 100% | not tested |

At 0 dB the noise is as loud as the music, and at -10 dB it has ten times the power. In extreme noise brute force holds up better, because a hash needs both of its peaks to survive.

Longer clips help. At -10 dB, the index identified 25% of 1-second clips, 70% at 2 seconds, 85% at 3 seconds, 97.5% at 5 seconds and 100% at 8 seconds.

These accuracy tests and the demo use Python's built-in `dict` as the index's table. The test suite checks that both tables give the same matches.

### Limits

It matches the same recording only. Covers, live versions, humming, and sped-up or pitch-shifted audio won't match.

## What's in the repo

| Path | Contents |
|---|---|
| `fingerprint/` | The package: spectrogram, peaks, hashing, hash table, index, brute-force baseline, song generator, audio helpers |
| `tests/` | Randomized tests |
| `demo.py` | End-to-end demo |
| `benchmark.py` | Speed and accuracy benchmarks |
| `make_figures.py`, `plot_style.py` | Explainer figures and chart styling |
| `audio_fingerprinting_demo.ipynb`, `build_notebook.py` | Walkthrough notebook and the script that builds it |
| `figures/`, `results/` | Charts and measured numbers |

---

Kai Saucedo. Course project for COMPSCI X404.1.
