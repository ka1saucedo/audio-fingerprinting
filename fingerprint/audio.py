"""Audio helpers: load WAV files, cut clips, and simulate real-world degradation."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, lfilter

from .spectrogram import SAMPLE_RATE


def load_wav(path, sr=SAMPLE_RATE):
    """Load a WAV file as mono float32 at `sr` Hz. O(n)."""
    file_sr, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.max(np.abs(x)) or 1.0
    x = x / peak
    if file_sr != sr:
        g = np.gcd(int(file_sr), int(sr))
        x = resample_poly(x, sr // g, file_sr // g).astype(np.float32)
    return x


def save_wav(path, x, sr=SAMPLE_RATE):
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def cut_clip(signal, start_sec, dur_sec, sr=SAMPLE_RATE):
    s = int(start_sec * sr)
    return signal[s: s + int(dur_sec * sr)].copy()


def add_noise(x, snr_db, rng=None):
    """Add white Gaussian noise at the given signal-to-noise ratio (dB). O(n)."""
    rng = rng or np.random.default_rng()
    p_signal = np.mean(x.astype(np.float64) ** 2)
    p_noise = p_signal / (10 ** (snr_db / 10))
    return (x + rng.standard_normal(len(x)) * np.sqrt(p_noise)).astype(np.float32)


def phone_recording(x, snr_db=5.0, rng=None, sr=SAMPLE_RATE):
    """Rough 'played in a cafe, recorded on a phone' simulation. O(n).

    volume change -> crude speaker band-pass (300-3400 Hz, like a phone line)
    -> a short room echo -> background noise.
    """
    rng = rng or np.random.default_rng()
    y = x * rng.uniform(0.3, 1.0)
    # 1st-order high-pass then low-pass (cheap band-pass)
    a_hp = np.exp(-2 * np.pi * 300 / sr)
    y = lfilter([1, -1], [1, -a_hp], y)
    a_lp = np.exp(-2 * np.pi * 3400 / sr)
    y = lfilter([1 - a_lp], [1, -a_lp], y)
    # echo at ~60 ms
    d = int(0.06 * sr)
    y[d:] += 0.4 * y[:-d]
    return add_noise(y.astype(np.float32), snr_db, rng)
