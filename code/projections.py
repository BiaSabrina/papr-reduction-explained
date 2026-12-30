"""Lower the PAPR by projecting back and forth between two sets."""
import numpy as np
from ofdm import papr_db, random_qpsk, to_subcarriers, to_time

SUBCARRIERS = 64
RESERVED = np.array([3, 9, 16, 22, 29, 35, 42, 48, 55, 61])
DATA = np.setdiff1d(np.arange(SUBCARRIERS), RESERVED)


def reduce_papr(symbol, limit_db=6.0, steps=200):
    """Return the symbol after `steps` rounds, and the PAPR of each round."""
    limit = np.sqrt(np.mean(np.abs(to_time(symbol)) ** 2) * 10 ** (limit_db / 10))
    current, history = symbol.copy(), [papr_db(symbol)]
    for _ in range(steps):
        # Set 1: signals with no peak above the limit. Cut what is above it.
        signal = to_time(current)
        size = np.abs(signal)
        signal = signal * np.minimum(1, limit / np.maximum(size, 1e-12))
        # Set 2: symbols that carry the original data. Put the data back.
        current = to_subcarriers(signal)
        current[DATA] = symbol[DATA]
        history.append(papr_db(current))
    return current, np.array(history)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    before, after, curves = [], [], []
    for _ in range(500):
        symbol = np.zeros(SUBCARRIERS, complex)
        symbol[DATA] = random_qpsk(rng, DATA.size)
        result, history = reduce_papr(symbol)
        assert np.allclose(result[DATA], symbol[DATA])  # the data did not change
        before.append(history[0]); after.append(history[-1]); curves.append(history)
    print(f"Average PAPR before: {np.mean(before):.1f} dB")
    print(f"Average PAPR after:  {np.mean(after):.1f} dB")
    mean = np.mean(curves, axis=0)
    for step in (0, 1, 5, 20, 50, 200):
        print(f"  after {step:3d} rounds: {mean[step]:.2f} dB")
