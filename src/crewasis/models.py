"""Model interface, shared helpers and reference baselines R0-R2 (not candidates)."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, normalize

from .schema import STRUCT_COLS, sigmoid


class Model:
    name = "model"

    def fit(self, train):
        raise NotImplementedError

    def predict(self, df):
        """Return probabilities in (0, 1), one per row."""
        raise NotImplementedError


class TextEmbedder:
    """TF-IDF -> truncated SVD -> L2 norm.

    STAND-IN for the image/text encoders in the papers (FashionCLIP, sentence encoders).
    Replace with a real encoder by providing fit(texts) / transform(texts) -> unit vectors.
    """

    def __init__(self, dim=16):
        self.dim = dim

    def fit(self, texts):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X = self.tfidf.fit_transform(texts)
        k = max(1, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        return self

    def transform(self, texts):
        Z = self.svd.transform(self.tfidf.transform(texts))
        return normalize(Z)


def struct_encoder(train):
    return OneHotEncoder(handle_unknown="ignore").fit(train[STRUCT_COLS])


def binomial_logit(X, y, n, C=1.0):
    """Logistic regression on counts: each row enters as y positives and n-y negatives."""
    m = X.shape[0]
    XX = sparse.vstack([X, X]) if sparse.issparse(X) else np.vstack([X, X])
    lab = np.r_[np.ones(m), np.zeros(m)]
    w = np.r_[np.asarray(y, float), np.asarray(n, float) - np.asarray(y, float)]
    w = w / w.sum() * (2 * m)  # normalise so C means the same on any exposure scale
    return LogisticRegression(C=C, max_iter=1000).fit(XX, lab, sample_weight=w)


class R0HistoricalMean(Model):
    name = "R0_hist_mean"

    def fit(self, train):
        self.p = float(train["y"].sum() / train["n"].sum())
        return self

    def predict(self, df):
        return np.full(len(df), self.p)


class R1StructuredLogit(Model):
    name = "R1_struct_logit"

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, train):
        self.enc = struct_encoder(train)
        X = self.enc.transform(train[STRUCT_COLS])
        self.clf = binomial_logit(X, train["y"], train["n"], self.C)
        return self

    def predict(self, df):
        return self.clf.predict_proba(self.enc.transform(df[STRUCT_COLS]))[:, 1]


class R2EmbeddingPCALogit(Model):
    """Demand-Estimation-style baseline: embeddings -> PCA -> logit (no choice sets needed)."""

    name = "R2_emb_pca_logit"

    def __init__(self, dim=8, C=1.0):
        self.dim, self.C = dim, C

    def fit(self, train):
        self.emb = TextEmbedder(self.dim).fit(train["concept_text"])
        Z = self.emb.transform(train["concept_text"])
        self.clf = binomial_logit(Z, train["y"], train["n"], self.C)
        return self

    def predict(self, df):
        return self.clf.predict_proba(self.emb.transform(df["concept_text"]))[:, 1]


def row_text(df):
    """Concept text plus structured fields as tokens, for text-regression models."""
    parts = df["concept_text"].astype(str)
    for c in STRUCT_COLS:
        parts = parts + " " + c + "_" + df[c].astype(str).str.replace(" ", "_")
    return parts


__all__ = ["Model", "TextEmbedder", "R0HistoricalMean", "R1StructuredLogit",
           "R2EmbeddingPCALogit", "binomial_logit", "struct_encoder", "row_text", "sigmoid"]
