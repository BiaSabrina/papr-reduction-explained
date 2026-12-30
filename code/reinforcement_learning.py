"""Q-learning: an agent learns to fill two reserved tones, one after the other."""
import itertools
import numpy as np
from ofdm import papr_db

SUBCARRIERS = 8
RESERVED = [2, 6]
DATA = [0, 1, 3, 4, 5, 7]
VALUES = np.array([1, 1j, -1, -1j, 0])                       # the 5 possible actions
MESSAGES = np.array(list(itertools.product([-1, 1], repeat=len(DATA))))  # 64 states


def papr_after(message, first, second):
    symbol = np.zeros(SUBCARRIERS, complex)
    symbol[DATA] = MESSAGES[message]
    symbol[RESERVED] = VALUES[first], VALUES[second]
    return papr_db(symbol)


def train(rng, episodes=60_000, step=0.1, explore=0.2):
    actions = len(VALUES)
    q_first = np.zeros((len(MESSAGES), actions))             # state: the message
    q_second = np.zeros((len(MESSAGES), actions, actions))   # state: message + first tone
    for _ in range(episodes):
        s = rng.integers(len(MESSAGES))
        a = rng.integers(actions) if rng.random() < explore else q_first[s].argmax()
        b = rng.integers(actions) if rng.random() < explore else q_second[s, a].argmax()
        reward = -papr_after(s, a, b)                        # lower PAPR, higher reward
        q_first[s, a] += step * (q_second[s, a].max() - q_first[s, a])
        q_second[s, a, b] += step * (reward - q_second[s, a, b])
    return q_first, q_second


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    empty = len(VALUES) - 1
    table = np.array([[[papr_after(s, a, b) for b in range(5)] for a in range(5)]
                      for s in range(len(MESSAGES))])
    print(f"Average PAPR, reserved tones empty: {table[:, empty, empty].mean():.1f} dB")
    print(f"Average PAPR, random choices:       {table.mean():.1f} dB")
    for episodes in (1_000, 5_000, 20_000, 60_000):
        q1, q2 = train(np.random.default_rng(1), episodes)
        a = q1.argmax(1)
        b = q2[np.arange(len(a)), a].argmax(1)
        print(f"Average PAPR, agent after {episodes:6,} attempts: {table[np.arange(len(a)), a, b].mean():.2f} dB")
    print(f"Average PAPR, best possible choice: {table.min((1, 2)).mean():.2f} dB")
