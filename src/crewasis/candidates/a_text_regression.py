"""Candidate A: text regression on logit(r) (Generative Brand Choice, LoRA fine-tuned LLM).

OFFLINE STAND-IN: ridge regression on TF-IDF of the concept text plus structured fields.
It keeps the task shape (text in, logit(r) out, exposure-weighted) but is NOT the paper's
LoRA-fine-tuned LLM. The real version needs torch + peft + a base LLM and is not built here.
To plug it in, supply a `regressor` object with fit(texts, targets, weights) and
predict(texts) -> logits.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from ..models import Model, row_text
from ..schema import sigmoid, smoothed_logit_rate


class _RidgeTextRegressor:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, texts, targets, weights):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        X = self.vec.fit_transform(texts)
        self.reg = Ridge(alpha=self.alpha).fit(X, targets, sample_weight=weights)
        return self

    def predict(self, texts):
        return self.reg.predict(self.vec.transform(texts))


class ATextRegression(Model):
    name = "A_text_regression"

    def __init__(self, regressor=None):
        self.regressor = regressor or _RidgeTextRegressor()

    def fit(self, train):
        w = train["n"].to_numpy(float)
        self.regressor.fit(row_text(train), smoothed_logit_rate(train), w / w.mean())
        return self

    def predict(self, df):
        return sigmoid(np.asarray(self.regressor.predict(row_text(df))))
