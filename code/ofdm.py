"""Small OFDM helpers shared by the three examples."""
import numpy as np

OVERSAMPLING = 8  # samples between subcarriers, so no peak is missed


def to_time(symbol):
    """Turn subcarrier values (last axis) into the signal that is transmitted."""
    n = symbol.shape[-1]
    padded = np.zeros(symbol.shape[:-1] + (n * OVERSAMPLING,), complex)
    padded[..., :n] = symbol
    return np.fft.ifft(padded, axis=-1) * OVERSAMPLING * np.sqrt(n)


def to_subcarriers(signal):
    """Inverse of to_time: read the subcarrier values back."""
    n = signal.shape[-1] // OVERSAMPLING
    return np.fft.fft(signal, axis=-1)[..., :n] / (OVERSAMPLING * np.sqrt(n))


def papr_db(symbol):
    """Peak-to-average power ratio in dB."""
    power = np.abs(to_time(symbol)) ** 2
    return 10 * np.log10(power.max(-1) / power.mean(-1))


def random_qpsk(rng, shape):
    """Random QPSK values with unit power."""
    return (rng.choice([-1, 1], shape) + 1j * rng.choice([-1, 1], shape)) / np.sqrt(2)
