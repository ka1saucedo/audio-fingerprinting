"""Short-Time Fourier Transform (STFT) -> magnitude spectrogram in dB.

A spectrogram turns a 1-D waveform into a 2-D "image": rows are time frames,
columns are frequency bins, and each cell holds how loud that frequency is at
that moment. Audio fingerprinting works on this image instead of raw samples.
"""
import numpy as np

SAMPLE_RATE = 8000      # Hz. 8 kHz keeps everything up to 4 kHz (melody range)
N_FFT = 1024            # samples per frame  -> 7.8 Hz per frequency bin
HOP = 256               # samples between frames -> 32 ms per time frame
N_BINS = N_FFT // 2     # we keep bins 0..511 (drop Nyquist) so a bin fits in 9 bits


def spectrogram(signal, n_fft=N_FFT, hop=HOP):
    """Return a (frames x bins) log-magnitude spectrogram in dB.

    Steps: slice the signal into overlapping frames, multiply each frame by a
    Hann window (reduces spectral leakage), FFT each frame, keep magnitudes.

    Time:  O(T * n_fft * log n_fft) where T = number of frames = ~len(signal)/hop
           (one FFT of size n_fft per frame).
    Space: O(T * n_fft) for the frame matrix and the output.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < n_fft:
        signal = np.pad(signal, (0, n_fft - len(signal)))
    n_frames = 1 + (len(signal) - n_fft) // hop
    # Build a (n_frames, n_fft) view of overlapping frames without copying.
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = signal[idx] * np.hanning(n_fft)[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1))[:, : n_fft // 2]
    return 20.0 * np.log10(mag + 1e-10)


def frames_to_seconds(frames, hop=HOP, sr=SAMPLE_RATE):
    """Convert a frame index (or array of them) to seconds. O(1)."""
    return np.asarray(frames) * hop / sr


def bin_to_hz(bins, n_fft=N_FFT, sr=SAMPLE_RATE):
    """Convert a frequency bin index (or array) to Hz. O(1)."""
    return np.asarray(bins) * sr / n_fft
