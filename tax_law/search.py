"""Rank texts by the words of a question, the way ``find`` ranks sections of the statute.

``find`` keeps its own copy because the staff hub's port must give the same answers letter for letter.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

from tax_law.find import _COMMON, _tokens


class Index:
    def __init__(self, docs: Iterable[tuple[str, str, str]]):
        """``docs`` is (key, heading, text)."""
        self.times: dict[str, dict[str, int]] = {}
        self.length: dict[str, int] = {}
        self.names: dict[str, set[str]] = {}
        for key, heading, text in docs:
            counts = Counter(_tokens(text))
            self.length[key], self.names[key] = sum(counts.values()), set(_tokens(heading))
            for w, n in counts.items():
                self.times.setdefault(w, {})[key] = n
        self.average = sum(self.length.values()) / max(len(self.length), 1)

    def scores(self, words: list[str]) -> dict[str, tuple[float, float]]:
        """``{key: (share of the telling words held, closeness)}``, for texts that hold more than half of the words that
        tell one subject from another. A word in the heading counts on top of those in the text."""
        telling = [w for w in words if w not in _COMMON] or words

        def has(key: str, w: str) -> bool:
            return w in self.names[key] or key in self.times.get(w, ())

        def close(key: str) -> float:
            total = 0.0
            for w in words:
                if at := self.times.get(w):
                    t = at.get(key, 0)
                    rare = math.log(1 + (len(self.length) - len(at) + 0.5) / (len(at) + 0.5))
                    total += rare * (t * 2.2 / (t + 1.2 * (0.25 + 0.75 * self.length[key] / self.average)) + 2 * (w in self.names[key]))
            return total

        out = {}
        for key in self.length:
            if words and 2 * (held := sum(has(key, w) for w in telling)) > len(telling):
                out[key] = (held / len(telling), close(key))
        return out

    def ranked(self, words: list[str]) -> list[str]:
        """Best first: most of the telling words, then the closest match."""
        scores = self.scores(words)
        return sorted(scores, key=lambda k: (-scores[k][0], -scores[k][1]))
