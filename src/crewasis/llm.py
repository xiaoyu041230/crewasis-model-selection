"""LLM backends for candidates C and D.

MockLLM is for plumbing tests only: its numbers carry no information about real buyers.
OpenAIBackend / AnthropicBackend are written but have NOT been run (no SDK or key here).
"""
import hashlib
import re


class LLMBackend:
    def complete(self, prompt: str) -> str:
        raise NotImplementedError


class MockLLM(LLMBackend):
    """Deterministic pseudo-answer from a hash of the prompt. Tests plumbing only."""

    def complete(self, prompt):
        h = int(hashlib.sha256(prompt.encode()).hexdigest(), 16)
        return f"{(h % 9000) / 100000 + 0.005:.4f}"


class OpenAIBackend(LLMBackend):
    """Not run. Needs `pip install openai` and OPENAI_API_KEY. Pass the model name explicitly."""

    def __init__(self, model, temperature=0.0):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("install the openai package to use OpenAIBackend") from e
        self.client, self.model, self.temperature = OpenAI(), model, temperature

    def complete(self, prompt):
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=16,
            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content


class AnthropicBackend(LLMBackend):
    """Not run. Needs `pip install anthropic` and ANTHROPIC_API_KEY. Pass the model name."""

    def __init__(self, model, temperature=0.0):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("install the anthropic package to use AnthropicBackend") from e
        self.client, self.model, self.temperature = anthropic.Anthropic(), model, temperature

    def complete(self, prompt):
        r = self.client.messages.create(
            model=self.model, max_tokens=16, temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text


_NUM = re.compile(r"(\d+(?:\.\d+)?)\s*(%?)")


def parse_probability(text, default=None):
    """Read a probability from an answer like '0.012', '1.2%' or '1.2 percent'."""
    m = _NUM.search(text or "")
    if not m:
        return default
    v = float(m.group(1))
    if m.group(2) == "%" or "percent" in (text or "").lower() or v > 1:
        v /= 100.0
    return min(max(v, 1e-6), 1 - 1e-6)
