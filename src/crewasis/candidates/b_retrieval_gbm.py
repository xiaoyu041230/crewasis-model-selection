"""Candidate B: similar-case retrieval + gradient boosting (Image-Based Similarity, PTCHM).

OFFLINE STAND-INS: text embeddings (TF-IDF+SVD) replace image embeddings (FashionCLIP), and
sklearn GradientBoostingRegressor replaces CatBoost (not installed). Same structure:
for each row, retrieve the most similar earlier creatives from OTHER entries, summarize their
outcomes, and feed those summaries plus structured fields to a boosted model.
Training rows get neighbours that exclude their own entry_id, so no row sees itself.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from ..models import Model, TextEmbedder, struct_encoder
from ..schema import STRUCT_COLS, sigmoid, smoothed_logit_rate


class BRetrievalGBM(Model):
    name = "B_retrieval_gbm"

    def __init__(self, k=5, dim=16, seed=0):
        self.k, self.dim, self.seed = k, dim, seed

    def _neighbour_features(self, E, exclude_ids=None):
        sims = E @ self.E_.T
        if exclude_ids is not None:
            sims = np.where(exclude_ids[:, None] == self.ids_[None, :], -np.inf, sims)
        k = min(self.k, self.E_.shape[0] - 1)
        top = np.argsort(-sims, axis=1)[:, :k]
        rows = np.arange(E.shape[0])[:, None]
        s = np.clip(sims[rows, top], 0, None)
        w = s ** 2 + 1e-9
        mean_logit = (w * self.logit_[top]).sum(1) / w.sum(1)
        return np.c_[mean_logit, s.max(1), s.mean(1)]

    def _design(self, df, E, exclude_ids=None):
        N = self._neighbour_features(E, exclude_ids)
        S = self.enc_.transform(df[STRUCT_COLS]).toarray()
        return np.c_[N, S, E]

    def fit(self, train):
        train = train.reset_index(drop=True)
        self.emb_ = TextEmbedder(self.dim).fit(train["concept_text"])
        self.E_ = self.emb_.transform(train["concept_text"])
        self.ids_ = train["entry_id"].to_numpy()
        self.logit_ = smoothed_logit_rate(train)
        self.enc_ = struct_encoder(train)
        X = self._design(train, self.E_, exclude_ids=self.ids_)
        w = train["n"].to_numpy(float)
        self.gbm_ = GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
            random_state=self.seed)
        self.gbm_.fit(X, self.logit_, sample_weight=w / w.mean())
        return self

    def predict(self, df):
        df = df.reset_index(drop=True)
        E = self.emb_.transform(df["concept_text"])
        return sigmoid(self.gbm_.predict(self._design(df, E)))
