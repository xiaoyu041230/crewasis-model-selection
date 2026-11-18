"""Candidate C: LLM imitating respondents, reading P(buy) (Using LLMs for Market Research).

Pipeline is written; the fine-tuning step is NOT run (needs API access and respondent-level
data, which we do not have). `export_finetune_jsonl` builds rate-level training examples from
labeled rows so a fine-tuning job can be started later. Without fine-tuning, `predict` calls
the backend zero-shot, and the result goes through the shared calibration step.
"""
import json

import numpy as np

from ..llm import LLMBackend, parse_probability
from ..models import Model

PROMPT = (
    "You are a shopper in this audience: {profile}\n"
    "You were shown this ad on {channel} in {market}:\n{concept}\n"
    "What is the probability (0 to 1) that you buy the advertised product within 14 days? "
    "Answer with a number only."
)


class CRespondentLLM(Model):
    name = "C_respondent_llm"

    def __init__(self, backend: LLMBackend, respondents, default_p=0.01, finetuned=False):
        """respondents: dict segment -> list of respondent profile strings."""
        self.backend, self.respondents = backend, respondents
        self.default_p, self.finetuned = default_p, finetuned

    def prompt(self, row, profile):
        return PROMPT.format(profile=profile, channel=row["channel"], market=row["market"],
                             concept=row["concept_text"])

    def fit(self, train):
        # Fine-tuning would happen here. Not run: see export_finetune_jsonl.
        return self

    def export_finetune_jsonl(self, train, path):
        with open(path, "w") as f:
            for _, row in train.iterrows():
                profile = self.respondents[row["segment"]][0]
                f.write(json.dumps({"prompt": self.prompt(row, profile),
                                    "completion": f"{row['y'] / row['n']:.5f}"}) + "\n")

    def predict(self, df):
        out = []
        for _, row in df.iterrows():
            profiles = self.respondents.get(row["segment"], [])
            ps = [parse_probability(self.backend.complete(self.prompt(row, pr)), None)
                  for pr in profiles]
            ps = [p for p in ps if p is not None]
            out.append(float(np.mean(ps)) if ps else self.default_p)
        return np.clip(np.array(out), 1e-6, 1 - 1e-6)
