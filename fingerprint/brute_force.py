"""Baseline: brute-force sliding comparison of constellation maps.

For every song and every possible start frame, line the clip's peaks up
against the song's peak map and count how many coincide. This is the
"compare against every song" approach the hash index is meant to avoid.
It uses the very same peaks, so any speed difference comes from the data
structure, not from better features.
"""
import numpy as np

from .peaks import find_peaks, peak_map
from .spectrogram import spectrogram, frames_to_seconds, N_BINS


class BruteForceMatcher:
    def __init__(self):
        self.maps = []     # one boolean (frames x bins) peak map per song
        self.names = []

    def add_song(self, signal, name=None):
        """Store the song's peak map. Time O(T*F log F), space O(T*F)."""
        spec = spectrogram(signal)
        self.maps.append(peak_map(find_peaks(spec), spec.shape[0], N_BINS))
        self.names.append(name if name is not None else f"song_{len(self.names):03d}")
        return len(self.names) - 1

    def query(self, signal):
        """Slide the clip over every song at every offset; return the best.

        Time:  O(sum over songs of (T_song - Tq + 1) * Pq)
               = O(N * L * Pq) where N = songs, L = frames per song,
               Pq = peaks in the clip.  Linear in the size of the database.
        Space: O(L * Pq) per song for the vectorized comparison.
        """
        q = find_peaks(spectrogram(signal))
        if len(q) == 0:
            return None
        tq, fq = q[:, 0], q[:, 1]
        span = int(tq.max()) + 1
        best = (-1, -1, -1)  # (score, song_id, offset)
        for sid, m in enumerate(self.maps):
            n_off = m.shape[0] - span + 1
            if n_off <= 0:
                continue
            offsets = np.arange(n_off)
            # scores[k] = number of clip peaks that land on a song peak at offset k
            scores = m[offsets[:, None] + tq[None, :], fq[None, :]].sum(axis=1)
            k = int(scores.argmax())
            if scores[k] > best[0]:
                best = (int(scores[k]), sid, k)
        score, sid, off = best
        return {"song_id": sid, "name": self.names[sid], "score": score,
                "offset_frames": off, "offset_seconds": float(frames_to_seconds(off)),
                "n_query_peaks": len(q)}
