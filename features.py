"""Stylistic (16 features) and lexical (TF-IDF) views for news headlines."""
import os, re, sys
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ext", "vaderSentiment"))
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # noqa: E402

_VADER = SentimentIntensityAnalyzer()
_WORD = re.compile(r"[A-Za-z0-9']+")
_PRON12 = {"i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours"}
STYLE_NAMES = ["n_words", "n_chars", "mean_word_len", "type_token_ratio", "capitalized_word_ratio",
               "all_caps_word_ratio", "exclamations", "questions", "quote_marks", "digit_ratio",
               "stopword_ratio", "pron_1st_2nd_ratio", "flesch_reading_ease", "flesch_kincaid_grade",
               "vader_compound", "has_colon_or_dash"]


def _syllables(w):
    w = w.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def style_features(title):
    words = _WORD.findall(title)
    nw = max(len(words), 1)
    lw = [w.lower() for w in words]
    syl = sum(_syllables(w) for w in words) if words else 1
    sents = max(len(re.findall(r"[.!?]+", title)), 1)
    return [
        len(words), len(title), np.mean([len(w) for w in words]) if words else 0.0,
        len(set(lw)) / nw,
        sum(w[0].isupper() for w in words) / nw,
        sum(w.isupper() and len(w) > 1 for w in words) / nw,
        title.count("!"), title.count("?"),
        sum(title.count(c) for c in "\"“”‘’'") - sum(w.count("'") for w in words),
        sum(c.isdigit() for c in title) / max(len(title), 1),
        sum(w in ENGLISH_STOP_WORDS for w in lw) / nw,
        sum(w in _PRON12 for w in lw) / nw,
        206.835 - 1.015 * (nw / sents) - 84.6 * (syl / nw),
        0.39 * (nw / sents) + 11.8 * (syl / nw) - 15.59,
        _VADER.polarity_scores(title)["compound"],
        float(bool(re.search(r":|\s[-–—]\s", title))),
    ]


def style_matrix(titles):
    return np.array([style_features(t) for t in titles], dtype=np.float64)


class Lexical:
    """Word 1-2 gram + character 3-5 gram TF-IDF (sublinear), each capped at 50k terms."""

    def __init__(self):
        self.w = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True,
                                 lowercase=True, stop_words="english", min_df=1)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000,
                                 sublinear_tf=True, lowercase=True, min_df=2)

    def fit_transform(self, t):
        return sparse.hstack([self.w.fit_transform(t), self.c.fit_transform(t)]).tocsr()

    def transform(self, t):
        return sparse.hstack([self.w.transform(t), self.c.transform(t)]).tocsr()

    def word(self, t):
        return self.w.transform(t)
