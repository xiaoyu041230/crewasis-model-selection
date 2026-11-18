"""Candidate D: LLM consumer-group personas plus calibration (Twin-2K-500).

Pipeline is written and NOT run against a real LLM. One persona per segment (a short, fixed,
launch-time description of that audience) asks the LLM for a purchase probability. The raw
value is known to be biased (the papers report distortions), so D is only used behind the
shared calibration step, which is reported before and after.
"""
import numpy as np

from ..llm import LLMBackend, parse_probability
from ..models import Model

PROMPT = (
    "Persona: {persona}\n"
    "Ad shown on {channel} in {market}:\n{concept}\n"
    "Estimate the share of people like this persona who will buy within 14 days of seeing the "
    "ad, as a number between 0 and 1. Answer with a number only."
)


class DPersonaLLM(Model):
    name = "D_persona_llm"

    def __init__(self, backend: LLMBackend, personas, n_samples=1, default_p=0.01):
        """personas: dict segment -> persona description (launch-time information only)."""
        self.backend, self.personas = backend, personas
        self.n_samples, self.default_p = n_samples, default_p

    def fit(self, train):
        return self  # zero-shot; calibration is handled by the shared wrapper

    def predict(self, df):
        out = []
        for _, row in df.iterrows():
            persona = self.personas.get(row["segment"])
            if persona is None:
                out.append(self.default_p)
                continue
            prompt = PROMPT.format(persona=persona, channel=row["channel"],
                                   market=row["market"], concept=row["concept_text"])
            ps = [parse_probability(self.backend.complete(prompt), None)
                  for _ in range(self.n_samples)]
            ps = [p for p in ps if p is not None]
            out.append(float(np.mean(ps)) if ps else self.default_p)
        return np.clip(np.array(out), 1e-6, 1 - 1e-6)
