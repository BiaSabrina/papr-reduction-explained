"""Train a small neural network, written in NumPy, to fill the reserved tones."""
import numpy as np
from ofdm import papr_db, random_qpsk, to_subcarriers, to_time

SUBCARRIERS = 16
RESERVED = np.array([2, 6, 11, 15])
DATA = np.setdiff1d(np.arange(SUBCARRIERS), RESERVED)


def make_symbols(rng, count):
    symbols = np.zeros((count, SUBCARRIERS), complex)
    symbols[:, DATA] = random_qpsk(rng, (count, DATA.size))
    return symbols


def teacher(symbols, limit_db=4.0, steps=200):
    """Find good reserved tones slowly, by projections. These are the labels."""
    power = np.mean(np.abs(to_time(symbols)) ** 2, -1, keepdims=True)
    limit = np.sqrt(power * 10 ** (limit_db / 10))
    current = symbols.copy()
    for _ in range(steps):
        signal = to_time(current)
        signal *= np.minimum(1, limit / np.maximum(np.abs(signal), 1e-12))
        current[:, RESERVED] = to_subcarriers(signal)[:, RESERVED]
    return current[:, RESERVED]


split = lambda z: np.concatenate([z.real, z.imag], -1)       # complex -> real
join = lambda r: r[..., :r.shape[-1] // 2] + 1j * r[..., r.shape[-1] // 2:]


class Network:
    """Two hidden layers with ReLU, trained with Adam."""

    def __init__(self, rng, sizes):
        self.w = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.w + self.b]
        self.v = [np.zeros_like(p) for p in self.w + self.b]
        self.t = 0

    def forward(self, x):
        self.layers = [x]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i < len(self.w) - 1:
                x = np.maximum(x, 0)
            self.layers.append(x)
        return x

    def train_step(self, x, target, rate):
        error = self.forward(x) - target
        grad, grad_w, grad_b = 2 * error / len(x), [], []
        for i in reversed(range(len(self.w))):
            grad_w.insert(0, self.layers[i].T @ grad)
            grad_b.insert(0, grad.sum(0))
            grad = (grad @ self.w[i].T) * (self.layers[i] > 0)
        self.t += 1
        for p, g, m, v in zip(self.w + self.b, grad_w + grad_b, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g ** 2 - v)
            p -= rate * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
        return np.mean(error ** 2)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    train, test = make_symbols(rng, 60_000), make_symbols(rng, 5_000)
    x, y = split(train[:, DATA]), split(teacher(train))
    net = Network(rng, [x.shape[1], 256, 256, y.shape[1]])
    epochs = 40
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        rate = 1e-3 * (1 - epoch / epochs) + 1e-5
        loss = np.mean([net.train_step(x[i], y[i], rate) for i in np.array_split(order, len(x) // 256)])
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}: training error {loss:.4f}")
    # Symbols that the network has never seen
    by_teacher, by_network = test.copy(), test.copy()
    by_teacher[:, RESERVED] = teacher(test)
    by_network[:, RESERVED] = join(net.forward(split(test[:, DATA])))
    print(f"Average PAPR, reserved tones empty: {papr_db(test).mean():.1f} dB")
    print(f"Average PAPR, neural network:       {papr_db(by_network).mean():.1f} dB")
    print(f"Average PAPR, teacher:              {papr_db(by_teacher).mean():.1f} dB")
