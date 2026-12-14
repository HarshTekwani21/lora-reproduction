"""From-scratch LoRA layer in NumPy (original educational code).

Idea from Hu et al. (2022): freeze the pretrained weight W0 and learn a
low-rank update  deltaW = (alpha / r) * B @ A ,  where
A has shape (r, in_features) and B has shape (out_features, r).
B is initialised to zero so deltaW = 0 at initialisation.
"""
import numpy as np


class LoRALinear:
    def __init__(self, in_features, out_features, rank, alpha=None, seed=0):
        if rank < 1:
            raise ValueError("rank must be >= 1")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        # alpha is a paper hyper-parameter; default alpha = 2*r -> scaling 2.
        self.alpha = float(alpha) if alpha is not None else 2.0 * self.rank
        self.scaling = self.alpha / self.rank
        rng = np.random.default_rng(seed)
        self.W0 = rng.normal(0.0, 0.5, size=(self.out_features, self.in_features))
        self.A = rng.normal(0.0, 0.1, size=(self.rank, self.in_features))
        self.B = np.zeros((self.out_features, self.rank))

    def delta_W(self):
        return self.scaling * (self.B @ self.A)

    def weight(self):
        return self.W0 + self.delta_W()

    def forward(self, X):
        """X: (N, in) -> (N, out)"""
        return X @ self.weight().T

    def trainable_params(self):
        return int(self.A.size + self.B.size)

    def train(self, X, y, steps=600, lr=0.05):
        """Hand-written gradient descent on A and B only (W0 frozen).

        Loss = mean squared error over all elements.
        Returns list of losses (initial loss first).
        """
        losses = []
        n, _ = X.shape
        denom = float(n * self.out_features)
        for _ in range(steps + 1):
            pred = self.forward(X)              # (N, out)
            err = pred - y                       # (N, out)
            loss = float(np.mean(err ** 2))
            losses.append(loss)
            if len(losses) > steps:
                break
            grad_W = (2.0 / denom) * (err.T @ X)          # (out, in)
            grad_delta = grad_W
            grad_B = self.scaling * (grad_delta @ self.A.T)   # (out, r)
            grad_A = self.scaling * (self.B.T @ grad_delta)   # (r, in)
            self.B -= lr * grad_B
            self.A -= lr * grad_A
        return losses


def train_full(X, y, W0, steps=600, lr=0.05):
    """Full fine-tuning baseline: train the whole delta matrix directly."""
    W = W0.copy()
    # start from W0, i.e. delta = 0, exactly like LoRA at init
    n, _ = X.shape
    out = W.shape[0]
    denom = float(n * out)
    losses = []
    for _ in range(steps + 1):
        pred = X @ W.T
        err = pred - y
        losses.append(float(np.mean(err ** 2)))
        if len(losses) > steps:
            break
        grad_W = (2.0 / denom) * (err.T @ X)
        W -= lr * grad_W
    return W, losses


def param_count_lora(rank, in_features, out_features):
    return int(rank * (in_features + out_features))
