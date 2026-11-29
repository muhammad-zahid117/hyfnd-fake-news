"""HyFND gated-fusion network, trained with autograd + Adam (CPU, NumPy)."""
import os, sys
import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ext", "autograd"))
import autograd.numpy as np  # noqa: E402
from autograd import grad  # noqa: E402

VIEWS = ("L", "S", "C")


def _init(rng, n_in, n_out):
    lim = onp.sqrt(6.0 / (n_in + n_out))  # Glorot uniform
    return rng.uniform(-lim, lim, (n_in, n_out)), onp.zeros(n_out)


class GatedFusion:
    def __init__(self, dims, views=VIEWS, fusion="gate", d=256, hidden=128, dropout=0.3,
                 lr=1e-3, wd=1e-4, batch=64, max_epochs=60, patience=6, seed=0):
        self.views, self.fusion, self.d = tuple(views), fusion, d
        self.dropout, self.lr, self.wd, self.batch = dropout, lr, wd, batch
        self.max_epochs, self.patience = max_epochs, patience
        self.rng = onp.random.default_rng(seed)
        p = {}
        for v in self.views:
            p["W" + v], p["b" + v] = _init(self.rng, dims[v], d)
        k = len(self.views)
        if fusion == "gate":
            p["Wg"], p["bg"] = _init(self.rng, k * d, k)
            fused = d
        else:  # plain concatenation of the projected views
            fused = k * d
        p["W1"], p["b1"] = _init(self.rng, fused, hidden)
        p["W2"], p["b2"] = _init(self.rng, hidden, 2)
        self.p = p

    def _forward(self, p, X, masks=None):
        hs = [np.maximum(0.0, np.dot(X[v], p["W" + v]) + p["b" + v]) for v in self.views]
        cat = np.concatenate(hs, axis=1)
        if self.fusion == "gate":
            s = np.dot(cat, p["Wg"]) + p["bg"]
            s = s - np.max(s, axis=1, keepdims=True)
            g = np.exp(s) / np.sum(np.exp(s), axis=1, keepdims=True)
            z = sum(g[:, i:i + 1] * hs[i] for i in range(len(hs)))
        else:
            g, z = None, cat
        if masks is not None:
            z = z * masks[0]
        h = np.maximum(0.0, np.dot(z, p["W1"]) + p["b1"])
        if masks is not None:
            h = h * masks[1]
        logits = np.dot(h, p["W2"]) + p["b2"]
        return logits, g

    def _loss(self, p, X, y, w, masks):
        logits, _ = self._forward(p, X, masks)
        m = np.max(logits, axis=1, keepdims=True)
        logp = logits - m - np.log(np.sum(np.exp(logits - m), axis=1, keepdims=True))
        nll = -np.sum(w[y] * logp[np.arange(len(y)), y]) / np.sum(w[y])
        l2 = sum(np.sum(p[k] ** 2) for k in p if k.startswith("W"))
        return nll + self.wd * l2

    def predict_proba(self, X):
        logits, g = self._forward(self.p, X)
        logits = onp.asarray(logits)
        e = onp.exp(logits - logits.max(1, keepdims=True))
        return e[:, 1] / e.sum(1), (None if g is None else onp.asarray(g))

    def fit(self, X, y, Xv, yv, score_fn):
        n = len(y)
        cnt = onp.bincount(y, minlength=2).astype(float)
        w = n / (2.0 * onp.maximum(cnt, 1))                     # inverse class frequency
        gfun = grad(self._loss)
        m = {k: onp.zeros_like(v) for k, v in self.p.items()}
        s = {k: onp.zeros_like(v) for k, v in self.p.items()}
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        best, best_p, bad = -1.0, None, 0
        self.history = []  # per epoch: mean training loss, validation score
        keep = 1.0 - self.dropout
        zdim = self.d if self.fusion == "gate" else self.d * len(self.views)
        for ep in range(self.max_epochs):
            order = self.rng.permutation(n)
            ep_loss, ep_n = 0.0, 0
            for i in range(0, n, self.batch):
                idx = order[i:i + self.batch]
                Xb = {v: X[v][idx] for v in self.views}
                masks = ((self.rng.random((len(idx), zdim)) < keep) / keep,
                         (self.rng.random((len(idx), self.p["W1"].shape[1])) < keep) / keep)
                gr = gfun(self.p, Xb, y[idx], w, masks)
                if getattr(self, "track_loss", False):
                    ep_loss += float(self._loss(self.p, Xb, y[idx], w, masks)) * len(idx); ep_n += len(idx)
                t += 1
                for k in self.p:
                    m[k] = b1 * m[k] + (1 - b1) * gr[k]
                    s[k] = b2 * s[k] + (1 - b2) * gr[k] ** 2
                    self.p[k] = self.p[k] - self.lr * (m[k] / (1 - b1 ** t)) / (onp.sqrt(s[k] / (1 - b2 ** t)) + eps)
            sc = score_fn(yv, self.predict_proba({v: Xv[v] for v in self.views})[0])
            self.history.append({"epoch": ep + 1, "train_loss": ep_loss / ep_n if ep_n else None, "val_score": float(sc)})
            if sc > best + 1e-6:
                best, best_p, bad = sc, {k: v.copy() for k, v in self.p.items()}, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.p, self.epochs_run, self.best_val = best_p, ep + 1, best
        return self

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))
