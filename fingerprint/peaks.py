"""Constellation map: pick the loudest local peaks of the spectrogram.

Keeping only strong local maxima throws away ~99% of the data but keeps the
points most likely to survive noise, compression and a cheap phone microphone.
"""
import numpy as np
from scipy.ndimage import maximum_filter

FREQ_NEIGHBORHOOD = 21   # bins  (~160 Hz) a peak must dominate
TIME_NEIGHBORHOOD = 11   # frames (~350 ms) a peak must dominate
MIN_DB_ABOVE_MEDIAN = 10.0


def find_peaks(spec, freq_size=FREQ_NEIGHBORHOOD, time_size=TIME_NEIGHBORHOOD,
               min_db_above_median=MIN_DB_ABOVE_MEDIAN):
    """Return peaks as an int array of shape (P, 2): columns (frame, bin), sorted by frame.

    A cell is a peak if it equals the max of its (time_size x freq_size)
    neighborhood AND is at least `min_db_above_median` dB louder than the
    spectrogram's median (so silence and noise floor do not produce peaks).

    Time:  O(T * F) - scipy's maximum_filter is separable and uses a running
           (van Herk/Gil-Werman style) max, so the cost does not grow with window size.
    Space: O(T * F) for the filtered copy.
    """
    local_max = maximum_filter(spec, size=(time_size, freq_size), mode="constant",
                               cval=-np.inf)
    threshold = np.median(spec) + min_db_above_median
    mask = (spec == local_max) & (spec > threshold)
    frames, bins = np.nonzero(mask)          # np.nonzero returns row-major order,
    return np.stack([frames, bins], axis=1)  # i.e. already sorted by frame


def peak_map(peaks, n_frames, n_bins):
    """Boolean (n_frames x n_bins) matrix with True at every peak. O(T*F) space."""
    m = np.zeros((n_frames, n_bins), dtype=bool)
    if len(peaks):
        m[peaks[:, 0], peaks[:, 1]] = True
    return m
