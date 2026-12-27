"""Shazam-style audio fingerprinting with a hash-table inverted index.

Pipeline: waveform -> spectrogram -> constellation of peaks -> peak-pair hashes
-> inverted index (hash -> [(song_id, offset)]) -> offset voting.
"""
from .spectrogram import spectrogram, SAMPLE_RATE, N_FFT, HOP, N_BINS
from .peaks import find_peaks, peak_map
from .hashing import generate_hashes, pack_hash, unpack_hash
from .hash_table import ChainedHashTable
from .index import FingerprintIndex, Match, fingerprint
from .brute_force import BruteForceMatcher
from .synth import make_song, make_library
from .audio import load_wav, save_wav, cut_clip, add_noise, phone_recording
