"""Scoring a memory by recency, importance and relevance, and watching it fade.

The score is the sum of three things the caller can weight: how recently the
memory was last used, how important it was judged at the time, and how well it
matches the current query. Decay is not a detail, it is the forgetting policy:
with recency weighted heavily the agent remembers the last thing said, with
importance weighted heavily it remembers the thing that mattered, and those two
agents behave differently a hundred turns later.
"""

import re
from dataclasses import dataclass, field as dc_field

WORD = re.compile(r"[a-z0-9]+")


def tokenise(text):
    return set(WORD.findall(text.lower()))


@dataclass
class Memory:
    id: str
    text: str
    importance: float = 5.0
    created_turn: int = 0
    last_used_turn: int = 0
    uses: int = 0

    def __post_init__(self):
        if not 0.0 <= self.importance <= 10.0:
            raise ValueError("memory %r has importance outside 0..10" % self.id)


@dataclass(frozen=True)
class Weights:
    recency: float = 1.0
    importance: float = 1.0
    relevance: float = 1.0
    decay: float = 0.97

    def __post_init__(self):
        if not 0.0 < self.decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")


def relevance(text, query_tokens):
    """Share of the query's words that the memory contains."""
    if not query_tokens:
        return 0.0
    return len(tokenise(text) & query_tokens) / len(query_tokens)


def recency(memory, turn, weights):
    age = max(0, turn - memory.last_used_turn)
    return weights.decay ** age


def score(memory, query_tokens, turn, weights):
    """A number in 0..3 with the default weights, comparable across memories."""
    return (
        weights.recency * recency(memory, turn, weights)
        + weights.importance * (memory.importance / 10.0)
        + weights.relevance * relevance(memory.text, query_tokens)
    )


@dataclass
class MemoryIndex:
    memories: list = dc_field(default_factory=list)
    weights: Weights = dc_field(default_factory=Weights)

    def add(self, memory):
        if any(existing.id == memory.id for existing in self.memories):
            raise ValueError("memory %r already exists" % memory.id)
        self.memories.append(memory)
        return memory

    def ranked(self, query, turn, weights=None):
        weights = weights or self.weights
        query_tokens = tokenise(query)
        scored = [(score(memory, query_tokens, turn, weights), memory) for memory in self.memories]
        return sorted(scored, key=lambda pair: (-pair[0], pair[1].id))

    def retrieve(self, query, turn, k=5, weights=None, touch=True):
        """Top k, and mark them used so their recency resets."""
        ranked = self.ranked(query, turn, weights)[:k]
        if touch:
            for _value, memory in ranked:
                memory.last_used_turn = turn
                memory.uses += 1
        return ranked

    def forgotten(self, turn, threshold=0.35, weights=None):
        """Memories that no query could bring back: below the threshold on importance and recency alone."""
        weights = weights or self.weights
        out = []
        for memory in self.memories:
            value = weights.recency * recency(memory, turn, weights) + weights.importance * (memory.importance / 10.0)
            ceiling = weights.recency + weights.importance + weights.relevance
            if value / ceiling < threshold:
                out.append(memory)
        return sorted(out, key=lambda memory: memory.id)
