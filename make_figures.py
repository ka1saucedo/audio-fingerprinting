"""Explainer figures for the slides and notebook.  Run:  python make_figures.py

Every picture here is produced by the project's own code on a synthetic song,
so the slides show exactly what the implementation does.
"""
import os
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from fingerprint import (FingerprintIndex, make_library, spectrogram, find_peaks, generate_hashes,
                         cut_clip, add_noise, unpack_hash)
from fingerprint.spectrogram import SAMPLE_RATE, HOP, frames_to_seconds, bin_to_hz
from fingerprint.hashing import MAX_DT, MAX_DF, FAN_OUT, MIN_DT
from plot_style import apply_style, INDEX_C, BRUTE_C, ACCENT_C, MUTED_C, INK

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
apply_style()

songs, names = make_library(20, duration=30.0)
song = songs[3]
SEG = song[: SAMPLE_RATE * 6]                         # first 6 s for close-ups
spec = spectrogram(SEG)
peaks = find_peaks(spec)
FMAX_BIN = 300                                         # show up to ~2.3 kHz
ext = [0, frames_to_seconds(spec.shape[0]), 0, bin_to_hz(FMAX_BIN)]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)


# 1. waveform -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 2.6))
t = np.arange(len(SEG)) / SAMPLE_RATE
ax.plot(t, SEG, color=INK, lw=0.4)
ax.set_xlim(0, 6); ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
ax.set_title("1. Raw audio: 48,000 numbers for 6 seconds")
fig.tight_layout(); save(fig, "fig1_waveform.png")

# 2. spectrogram -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.imshow(spec[:, :FMAX_BIN].T, origin="lower", aspect="auto", extent=ext, cmap="magma",
          vmin=np.percentile(spec, 40), vmax=spec.max())
ax.grid(False)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
ax.set_title("2. Spectrogram (STFT): which frequencies are loud, and when")
fig.tight_layout(); save(fig, "fig2_spectrogram.png")

# 3. constellation over spectrogram ----------------------------------------
vis = peaks[peaks[:, 1] < FMAX_BIN]
fig, ax = plt.subplots(figsize=(10, 4))
ax.imshow(spec[:, :FMAX_BIN].T, origin="lower", aspect="auto", extent=ext, cmap="Greys",
          vmin=np.percentile(spec, 40), vmax=spec.max(), alpha=0.55)
ax.grid(False)
ax.scatter(frames_to_seconds(vis[:, 0]), bin_to_hz(vis[:, 1]), s=14, color=INDEX_C, zorder=3)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
ax.set_title(f"3. Constellation map: keep only local peaks ({len(peaks)} points of {spec.size:,} cells)")
fig.tight_layout(); save(fig, "fig3_constellation.png")

# 3b. constellation alone ----------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.scatter(frames_to_seconds(vis[:, 0]), bin_to_hz(vis[:, 1]), s=14, color=INDEX_C)
ax.set_xlim(ext[0], ext[1]); ax.set_ylim(0, ext[3])
ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
ax.set_title("The song is now a sparse set of (time, frequency) points")
fig.tight_layout(); save(fig, "fig3b_constellation_only.png")

# 4. target zone & pairing --------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.scatter(frames_to_seconds(vis[:, 0]), bin_to_hz(vis[:, 1]), s=14, color="#9CA3AF")
# pick an anchor in the middle with enough partners
mid = [i for i in range(len(peaks)) if 40 < peaks[i, 0] < 80 and 80 < peaks[i, 1] < 220]
ai = mid[len(mid) // 2]
at, af = peaks[ai]
partners = []
for j in range(ai + 1, len(peaks)):
    dt = peaks[j, 0] - at
    if dt > MAX_DT or len(partners) >= FAN_OUT:
        break
    if dt >= MIN_DT and abs(int(peaks[j, 1]) - int(af)) <= MAX_DF:
        partners.append(peaks[j])
x0, y0 = frames_to_seconds(at), bin_to_hz(af)
ax.add_patch(Rectangle((frames_to_seconds(at + MIN_DT), bin_to_hz(af - MAX_DF)),
                       frames_to_seconds(MAX_DT - MIN_DT), bin_to_hz(2 * MAX_DF),
                       fill=True, alpha=0.08, color=INDEX_C, lw=0))
ax.add_patch(Rectangle((frames_to_seconds(at + MIN_DT), bin_to_hz(af - MAX_DF)),
                       frames_to_seconds(MAX_DT - MIN_DT), bin_to_hz(2 * MAX_DF),
                       fill=False, ls="--", color=INDEX_C, lw=1.2))
for pt, pf in partners:
    ax.plot([x0, frames_to_seconds(pt)], [y0, bin_to_hz(pf)], color=INDEX_C, lw=1.2, alpha=0.8)
    ax.scatter(frames_to_seconds(pt), bin_to_hz(pf), s=30, color=INDEX_C, zorder=3)
ax.scatter([x0], [y0], s=110, color=BRUTE_C, zorder=4, edgecolor="white", lw=1.5)
ax.text(x0, y0 + 90, "anchor", color=BRUTE_C, ha="center", fontweight="bold")
ax.text(frames_to_seconds(at + MAX_DT) - 0.05, bin_to_hz(af + MAX_DF) - 120, "target zone",
        color=INDEX_C, ha="right", fontweight="bold")
ax.set_xlim(ext[0], ext[1]); ax.set_ylim(0, ext[3])
ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
ax.set_title(f"4. Pair each anchor with up to {FAN_OUT} peaks in its target zone")
fig.tight_layout(); save(fig, "fig4_target_zone.png")
pt, pf = partners[0]
example_pair = (int(af), int(pf), int(pt - at), int(at))

# 5. Offset voting: scatter + histogram ---------------------------------------
idx = FingerprintIndex()
for s, nm in zip(songs, names):
    idx.add_song(s, nm)
rng = np.random.default_rng(11)
clip = add_noise(cut_clip(songs[3], 12.0, 5.0), 0, rng)
match, votes = idx.query(clip, return_votes=True)
_, qh = (lambda p: (p, generate_hashes(p)))(find_peaks(spectrogram(clip)))
q_lookup = {}
for h, tq in qh:
    q_lookup.setdefault(h, []).append(tq)
true_pts, wrong_pts = [], []
wrong_id = max((sid for sid in range(len(songs)) if sid != 3),
               key=lambda sid: max([c for (s2, o), c in votes.items() if s2 == sid] or [0]))
for h, tqs in q_lookup.items():
    for sid, ts in idx.table.get(h, ()):
        for tq in tqs:
            if sid == 3:
                true_pts.append((tq, ts))
            elif sid == wrong_id:
                wrong_pts.append((tq, ts))
true_pts, wrong_pts = np.array(true_pts), np.array(wrong_pts)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
best_wrong = max(((o, c) for (s2, o), c in votes.items() if s2 == wrong_id), key=lambda x: x[1])[0]
for ax, pts, title, c, off in [(axes[0], true_pts, f"Correct song ({names[3]})", ACCENT_C, match.offset_frames),
                               (axes[1], wrong_pts, f"Wrong song ({names[wrong_id]})", BRUTE_C, best_wrong)]:
    if len(pts):
        on = (pts[:, 1] - pts[:, 0]) == off
        ax.scatter(frames_to_seconds(pts[~on, 0]), frames_to_seconds(pts[~on, 1]), s=6, color="#D1D5DB")
        ax.scatter(frames_to_seconds(pts[on, 0]), frames_to_seconds(pts[on, 1]), s=14, color=c, zorder=3,
                   label=f"{on.sum()} hashes on the best diagonal")
        ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_xlabel("Time in clip (s)"); ax.set_ylabel("Time in song (s)"); ax.set_title(title)
    ax.set_xlim(0, 5); ax.set_ylim(0, 30)
fig.suptitle("5. Matching hashes: a true match forms a diagonal line", fontweight="bold")
fig.tight_layout(); save(fig, "fig5_match_scatter.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
for ax, sid, title, c in [(axes[0], 3, f"Correct song: tall spike", ACCENT_C),
                          (axes[1], wrong_id, f"Wrong song: flat noise", BRUTE_C)]:
    offs = Counter({o: v for (s2, o), v in votes.items() if s2 == sid})
    if offs:
        xs = np.array(sorted(offs)); ys = np.array([offs[x] for x in xs])
        ax.bar(frames_to_seconds(xs), ys, width=0.08, color=c)
    ax.set_xlabel("Offset = t_song - t_clip (s)"); ax.set_ylabel("Votes"); ax.set_title(title)
    ax.set_xlim(-5, 30)
    ax.set_ylim(0, match.score * 1.15)
axes[0].annotate(f"{match.score} votes at {match.offset_seconds:.2f} s\n(clip was cut at 12.00 s)",
                 (match.offset_seconds, match.score), xytext=(14, match.score * 0.75),
                 arrowprops=dict(arrowstyle="->", color=INK), fontsize=10)
fig.suptitle("6. Offset histogram: votes pile up on ONE offset for the right song", fontweight="bold")
fig.tight_layout(); save(fig, "fig6_offset_histogram.png")

# 7. posting-list length distribution ------------------------------------------
lens = np.array([len(v) for v in idx.table.values()])
fig, ax = plt.subplots(figsize=(8, 4))
vals, cnts = np.unique(np.minimum(lens, 10), return_counts=True)
ax.bar([str(v) if v < 10 else "10+" for v in vals], cnts, color=INDEX_C)
ax.set_yscale("log")
ax.set_xlabel("Postings per hash key"); ax.set_ylabel("Number of keys (log)")
ax.set_title(f"Most hashes are rare: {100 * np.mean(lens == 1):.0f}% of keys point to one location")
fig.tight_layout(); save(fig, "fig7_posting_lengths.png")

with open(os.path.join(FIG, "figure_facts.txt"), "w") as f:
    f.write(f"peaks_in_6s={len(peaks)} cells={spec.size}\n")
    f.write(f"example_pair f1={example_pair[0]} f2={example_pair[1]} dt={example_pair[2]} t_anchor={example_pair[3]}\n")
    f.write(f"match={match}\nwrong_id={wrong_id}\n")
    f.write(f"index_stats={idx.stats()}\n")
print("figures written to", FIG)
print(open(os.path.join(FIG, "figure_facts.txt")).read())
