"""Inverted index: fingerprint hash -> [(song_id, anchor_frame), ...] plus offset voting.

Matching idea: if a clip really comes from song S starting at frame k, then
every hash the clip shares with S satisfies

        anchor_frame_in_song - anchor_frame_in_clip = k   (same k for all!)

Random coincidental hash matches land on scattered offsets, but true matches
pile up on ONE offset. So we vote in a histogram keyed by (song_id, offset)
and the tallest bar wins. This turns "is this the same song?" into counting.
"""
import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass

from .hashing import generate_hashes
from .hash_table import ChainedHashTable
from .peaks import find_peaks
from .spectrogram import spectrogram, frames_to_seconds


def fingerprint(signal):
    """signal -> (peaks, hashes). Time O(T*F log F + P*fan_out)."""
    spec = spectrogram(signal)
    peaks = find_peaks(spec)
    return peaks, generate_hashes(peaks)


@dataclass
class Match:
    song_id: int
    name: str
    score: int            # votes in the winning (song, offset) bin
    offset_frames: int    # where in the song the clip starts
    offset_seconds: float
    n_query_hashes: int
    n_candidates: int     # total postings examined (hash hits)
    confidence: float     # score / n_query_hashes

    def __str__(self):
        return (f"{self.name} (id {self.song_id}) at {self.offset_seconds:.2f}s, "
                f"score {self.score}/{self.n_query_hashes} hashes")


class FingerprintIndex:
    """Song database backed by a hash-table inverted index.

    backend="dict"   -> Python's built-in dict of lists (fast, C implementation)
    backend="custom" -> our ChainedHashTable (same asymptotics, pure Python)
    """

    def __init__(self, backend="dict"):
        self.backend = backend
        self.table = defaultdict(list) if backend == "dict" else ChainedHashTable()
        self.names = []
        self.n_postings = 0

    # ---------------- building ----------------
    def add_song(self, signal, name=None):
        """Fingerprint one song and insert all its hashes.

        Time:  O(T*F log F) for the spectrogram + O(H) inserts, each O(1)
               average, where H = hashes in the song (~ P * fan_out).
        Space: O(H) new postings.
        """
        song_id = len(self.names)
        self.names.append(name if name is not None else f"song_{song_id:03d}")
        _, hashes = fingerprint(signal)
        if self.backend == "dict":
            for h, t in hashes:
                self.table[h].append((song_id, t))
        else:
            for h, t in hashes:
                self.table.append(h, (song_id, t))
        self.n_postings += len(hashes)
        return song_id

    # ---------------- querying ----------------
    def _lookup(self, h):
        return self.table.get(h, ())

    def query(self, signal, top_k=1, return_votes=False):
        """Identify a clip.

        Time:  O(Tq*F log F) to fingerprint the clip (Tq = clip frames)
               + O(Hq) hash lookups, each O(1) average
               + O(C) votes, where C = total postings returned
                 (C ~ Hq * average posting-list length, which grows only
                  slowly with the database because hashes are specific).
               Crucially: independent of the total length of the database.
        Space: O(C) for the vote counter.
        """
        _, hashes = fingerprint(signal)
        votes = Counter()
        n_candidates = 0
        for h, t_query in hashes:
            for song_id, t_song in self._lookup(h):
                votes[(song_id, t_song - t_query)] += 1
                n_candidates += 1
        if not votes:
            result = [] if top_k > 1 else None
            return (result, votes) if return_votes else result

        # best offset per song, then rank songs
        best_per_song = {}
        for (sid, off), c in votes.items():
            if c > best_per_song.get(sid, (0, 0))[0]:
                best_per_song[sid] = (c, off)
        # Top-k songs with a heap (week 5): O(S log k) instead of sorting all S songs O(S log S)
        ranked = heapq.nlargest(top_k, best_per_song.items(), key=lambda kv: kv[1][0])
        nq = max(len(hashes), 1)
        matches = [Match(sid, self.names[sid], c, off, float(frames_to_seconds(off)),
                         len(hashes), n_candidates, c / nq)
                   for sid, (c, off) in ranked]
        result = matches if top_k > 1 else matches[0]
        return (result, votes) if return_votes else result

    # ---------------- stats ----------------
    def stats(self):
        n_keys = len(self.table)
        return {
            "songs": len(self.names),
            "distinct_hashes": n_keys,
            "postings": self.n_postings,
            "avg_postings_per_hash": self.n_postings / max(n_keys, 1),
        }
