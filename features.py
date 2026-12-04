"""Common front end of both systems: 8 kHz audio -> log-mel spectrogram.

Settings follow Chang et al. (2021), Table 2, except the window: the report
uses a Hamming window where the paper uses Hann.
"""
import numpy as np

SAMPLE_RATE = 8000
N_FFT = 1024  # 128 ms
HOP = 256  # 32 ms, so a 1 s segment gives 32 frames
N_MELS = 256
F_MIN = 300.0
F_MAX = 4000.0
DYNAMIC_RANGE_DB = 80.0
POWER_FLOOR = 1e-10


def hz_to_mel(f):
    """Slaney mel scale: linear below 1 kHz, logarithmic above (librosa's default)."""
    f = np.asarray(f, dtype=np.float64)
    log_step = np.log(6.4) / 27.0
    return np.where(f < 1000.0, 3.0 * f / 200.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / log_step)


def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    log_step = np.log(6.4) / 27.0
    return np.where(m < 15.0, 200.0 * m / 3.0, 1000.0 * np.exp(log_step * (m - 15.0)))


def mel_filterbank(sample_rate=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX):
    """Triangular filters, each normalized to unit area, shape (n_mels, n_fft // 2 + 1)."""
    fft_freqs = np.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    lower, center, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (fft_freqs - lower) / (center - lower)
    falling = (upper - fft_freqs) / (upper - center)
    weights = np.maximum(0.0, np.minimum(rising, falling))
    return weights * (2.0 / (upper - lower))


MEL_FILTERS = mel_filterbank()
# Periodic window, the usual convention for spectral analysis.
WINDOW = np.hamming(N_FFT + 1)[:-1]


def power_spectrogram(audio):
    """|STFT|^2 of Hamming-windowed frames, shape (n_fft // 2 + 1, frames).

    The signal is zero-padded by half a window on each side so that frame t is
    centred on sample t * HOP.
    """
    padded = np.pad(np.asarray(audio, dtype=np.float64), N_FFT // 2)
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:n_frames]
    return (np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2).T


def log_mel(audio):
    """Log-power mel spectrogram in dB, shape (N_MELS, frames).

    Values more than DYNAMIC_RANGE_DB below the loudest bin are clipped.
    """
    mel_power = MEL_FILTERS @ power_spectrogram(audio)
    db = 10.0 * np.log10(np.maximum(mel_power, POWER_FLOOR))
    return np.maximum(db, db.max() - DYNAMIC_RANGE_DB).astype(np.float32)
