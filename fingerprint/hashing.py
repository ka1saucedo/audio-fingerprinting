"""Combinatorial hashing of peak pairs (the "Shazam" trick).

A single peak (frame, bin) is a weak key: a 440 Hz peak shows up in thousands
of songs. A PAIR of peaks (f1, f2, dt) is far more specific, and because it
stores the time GAP rather than absolute time, it does not care where in the
song the clip started. Each anchor peak is paired with the next few peaks that
fall inside a "target zone" ahead of it.

Hash layout (26 bits packed into one Python int):

    | f1 : 9 bits | f2 : 9 bits | dt : 8 bits |
"""
import numpy as np

FAN_OUT = 10            # pair each anchor with up to this many target peaks
MIN_DT = 4              # target zone starts ~130 ms after the anchor (skip same-chord peaks)
MAX_DT = 100            # ... and ends ~3.2 s later (must fit in 8 bits)
MAX_DF = 120            # target must be within +-120 bins (~940 Hz) of the anchor

F_BITS, DT_BITS = 9, 8
F_MASK, DT_MASK = (1 << F_BITS) - 1, (1 << DT_BITS) - 1


def pack_hash(f1, f2, dt):
    """Pack (f1, f2, dt) into one integer. O(1) time and space."""
    return ((int(f1) & F_MASK) << (F_BITS + DT_BITS)) | ((int(f2) & F_MASK) << DT_BITS) | (int(dt) & DT_MASK)


def unpack_hash(h):
    """Inverse of pack_hash. O(1)."""
    return (h >> (F_BITS + DT_BITS)) & F_MASK, (h >> DT_BITS) & F_MASK, h & DT_MASK


def generate_hashes(peaks, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT, max_df=MAX_DF):
    """Turn a peak list (sorted by frame) into a list of (hash, anchor_frame).

    For every anchor peak i we scan forward through peaks j > i, stopping when
    the time gap exceeds max_dt or once we have `fan_out` pairs.

    Time:  O(P * fan_out) amortized - each anchor emits at most fan_out pairs;
           the forward scan skips at most a handful of peaks outside the
           frequency band before hitting max_dt.  (Worst case O(P * k) where
           k = peaks inside one max_dt window.)
    Space: O(P * fan_out) hashes.
    """
    out = []
    n = len(peaks)
    frames = peaks[:, 0] if n else np.empty(0, dtype=int)
    bins = peaks[:, 1] if n else np.empty(0, dtype=int)
    for i in range(n):
        t1, f1 = frames[i], bins[i]
        paired = 0
        j = i + 1
        while j < n and paired < fan_out:
            dt = frames[j] - t1
            if dt > max_dt:
                break
            if dt >= min_dt and abs(int(bins[j]) - int(f1)) <= max_df:
                out.append((pack_hash(f1, bins[j], dt), int(t1)))
                paired += 1
            j += 1
    return out
