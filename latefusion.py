"""Late gated fusion (HyFND-LGF): a per-item softmax gate over the logits of three view classifiers.

Each view keeps its full-resolution features inside its own linear classifier (the lexical view stays
sparse), and the gate, conditioned on the stylistic features and the view logits, decides how much each
view's opinion counts for this headline. Trained with autograd + Adam, full batch, early stopping on
validation F1."""
import os, sys
import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ext", "autograd"))
import autograd.numpy as np  # noqa: E402
from autograd import grad  # noqa: E402


class LateGate:
    def __init__(self, n_gate_in, n_views=3, hidden=16, lr=1e-2, wd=1e-3, max_epochs=400, patience=40, seed=0):
        rng = onp.random.default_rng(seed)
        lim1 = onp.sqrt(6.0 / (n_gate_in + hidden)); lim2 = onp.sqrt(6.0 / (hidden + n_views))
        self.p = {"W1": rng.uniform(-lim1, lim1, (n_gate_in, hidden)), "b1": onp.zeros(hidden),
                  "W2": rng.uniform(-lim2, lim2, (hidden, n_views)), "b2": onp.zeros(n_views),
                  "a": onp.ones(n_views), "c": onp.zeros(1)}
        self.lr, self.wd, self.max_epochs, self.patience = lr, wd, max_epochs, patience

    def _gate(self, p, U):
        h = np.tanh(np.dot(U, p["W1"]) + p["b1"])
        s = np.dot(h, p["W2"]) + p["b2"]
        s = s - np.max(s, axis=1, keepdims=True)
        return np.exp(s) / np.sum(np.exp(s), axis=1, keepdims=True)

    def _logit(self, p, U, Lg):
        g = self._gate(p, U)
        return np.sum(g * Lg * p["a"], axis=1) + p["c"][0], g

    def _loss(self, p, U, Lg, y, w):
        z, _ = self._logit(p, U, Lg)
        # weighted binary cross-entropy, numerically stable
        ll = y * -np.logaddexp(0.0, -z) + (1 - y) * -np.logaddexp(0.0, z)
        nll = -np.sum(w[y] * ll) / np.sum(w[y])
        return nll + self.wd * (np.sum(p["W1"] ** 2) + np.sum(p["W2"] ** 2))

    def predict_proba(self, U, Lg):
        z, g = self._logit(self.p, U, Lg)
        z = onp.asarray(z)
        return 1.0 / (1.0 + onp.exp(-z)), onp.asarray(g)

    def fit(self, U, Lg, y, Uv=None, Lv=None, yv=None, score_fn=None, epochs=None):
        """With validation data: early stopping on score_fn. Without: train for a fixed number of epochs."""
        cnt = onp.bincount(y, minlength=2).astype(float)
        w = len(y) / (2.0 * onp.maximum(cnt, 1))
        gfun = grad(self._loss)
        m = {k: onp.zeros_like(v) for k, v in self.p.items()}
        s = {k: onp.zeros_like(v) for k, v in self.p.items()}
        best, best_p, bad, n_ep = -1.0, None, 0, epochs or self.max_epochs
        for ep in range(n_ep):
            gr = gfun(self.p, U, Lg, y, w)
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]
                s[k] = 0.999 * s[k] + 0.001 * gr[k] ** 2
                self.p[k] = self.p[k] - self.lr * (m[k] / (1 - 0.9 ** (ep + 1))) / (onp.sqrt(s[k] / (1 - 0.999 ** (ep + 1))) + 1e-8)
            if score_fn is not None:
                sc = score_fn(yv, self.predict_proba(Uv, Lv)[0])
                if sc > best + 1e-6:
                    best, best_p, bad, self.best_epoch = sc, {k: v.copy() for k, v in self.p.items()}, 0, ep + 1
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_p is not None:
            self.p, self.best_val = best_p, best
        else:
            self.best_epoch = n_ep
        return self
