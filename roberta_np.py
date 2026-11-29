"""Frozen RoBERTa-base encoder in pure NumPy (post-LN, 12 layers, 12 heads, 768 hidden).
Weights come from load_weights.py. Byte-level BPE tokenizer reimplemented from the GPT-2 scheme."""
import json, os, re
from functools import lru_cache
import numpy as np
from scipy.special import erf

W = os.path.join(os.path.dirname(__file__), "weights")
PAD, BOS, EOS, UNK = 1, 0, 2, 3


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


# Approximation of the GPT-2 pre-tokenization pattern using the standard `re` module.
_PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")


class Tokenizer:
    def __init__(self):
        d = json.load(open(os.path.join(W, "bpe.json")))
        self.vocab = d["vocab"]
        self.ranks = {tuple(m): i for i, m in enumerate(d["merges"])}
        self.b2u = _bytes_to_unicode()

    @lru_cache(maxsize=200000)
    def _bpe(self, token):
        word = tuple(token)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, 1e18))
            if best not in self.ranks:
                break
            a, b = best
            new, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new.append(a + b); i += 2
                else:
                    new.append(word[i]); i += 1
            word = tuple(new)
        return word

    def encode(self, text, max_len=64):
        ids = [BOS]
        for piece in _PAT.findall(text):
            u = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            ids.extend(self.vocab.get(t, UNK) for t in self._bpe(u))
        ids = ids[: max_len - 1] + [EOS]
        return ids


def _ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


class Roberta:
    def __init__(self, qkv_layout="split_before"):
        z = np.load(os.path.join(W, "roberta_base.npz"))
        p = "curated_encoder."
        self.we = z[p + "embeddings.inner.word_embeddings.weight"]
        self.pe = z[p + "embeddings.inner.position_embeddings.weight"]
        self.te = z[p + "embeddings.inner.token_type_embeddings.weight"]
        self.eg, self.eb = z[p + "embeddings.inner.layer_norm.weight"], z[p + "embeddings.inner.layer_norm.bias"]
        self.layers = []
        for i in range(12):
            q = f"{p}layers.{i}."
            self.layers.append({k: z[q + k] for k in [
                "mha.input.weight", "mha.input.bias", "mha.output.weight", "mha.output.bias",
                "attn_output_layernorm.weight", "attn_output_layernorm.bias",
                "ffn.intermediate.weight", "ffn.intermediate.bias", "ffn.output.weight", "ffn.output.bias",
                "ffn_output_layernorm.weight", "ffn_output_layernorm.bias"]})
        self.layout = qkv_layout
        self.tok = Tokenizer()
        self.H, self.D = 12, 64

    def _heads(self, qkv, B, T):
        H, D = self.H, self.D
        if self.layout == "split_before":  # [q | k | v], each then split into heads
            q, k, v = np.split(qkv, 3, axis=-1)
            f = lambda x: x.reshape(B, T, H, D).transpose(0, 2, 1, 3)
            return f(q), f(k), f(v)
        # split_after: per-head interleaved [q_h k_h v_h]
        x = qkv.reshape(B, T, H, 3 * D).transpose(0, 2, 1, 3)
        return np.split(x, 3, axis=-1)

    def forward(self, ids, mask):
        B, T = ids.shape
        pos = (np.cumsum(mask, axis=1) * mask + PAD).astype(np.int64)  # RoBERTa position ids
        x = self.we[ids] + self.pe[pos] + self.te[0]
        x = _ln(x, self.eg, self.eb)
        bias = np.where(mask[:, None, None, :] > 0, 0.0, -1e9).astype(np.float32)
        for L in self.layers:
            qkv = x @ L["mha.input.weight"].T + L["mha.input.bias"]
            q, k, v = self._heads(qkv, B, T)
            s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.D) + bias
            s = s - s.max(-1, keepdims=True)
            a = np.exp(s); a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, self.H * self.D)
            o = o @ L["mha.output.weight"].T + L["mha.output.bias"]
            x = _ln(x + o, L["attn_output_layernorm.weight"], L["attn_output_layernorm.bias"])
            h = _gelu(x @ L["ffn.intermediate.weight"].T + L["ffn.intermediate.bias"])
            h = h @ L["ffn.output.weight"].T + L["ffn.output.bias"]
            x = _ln(x + h, L["ffn_output_layernorm.weight"], L["ffn_output_layernorm.bias"])
        return x

    def embed(self, texts, batch_size=64, max_len=64, with_cls=False):
        """Mean-pooled last-layer embedding over real tokens (BOS/EOS/pad excluded).
        with_cls=True also returns the last-layer state of the start token <s> (RoBERTa's [CLS])."""
        out = np.zeros((len(texts), 768), dtype=np.float32)
        cls = np.zeros((len(texts), 768), dtype=np.float32)
        enc = [self.tok.encode(t, max_len) for t in texts]
        order = np.argsort([len(e) for e in enc])  # length bucketing for speed
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            T = max(len(enc[i]) for i in idx)
            ids = np.full((len(idx), T), PAD, dtype=np.int64)
            mask = np.zeros((len(idx), T), dtype=np.float32)
            for r, i in enumerate(idx):
                ids[r, :len(enc[i])] = enc[i]; mask[r, :len(enc[i])] = 1
            h = self.forward(ids, mask).astype(np.float32)
            m = mask.copy(); m[:, 0] = 0
            m[np.arange(len(idx)), mask.sum(1).astype(int) - 1] = 0
            m[m.sum(1) == 0, 0] = 1
            out[idx] = (h * m[..., None]).sum(1) / m.sum(1, keepdims=True)
            cls[idx] = h[:, 0]
        return (out, cls) if with_cls else out
