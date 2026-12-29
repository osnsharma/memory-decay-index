"""What an agent remembers at turn 5, 30 and 60, and under which weighting."""

import json
from pathlib import Path

from memindex.store import Memory, MemoryIndex, Weights

raw = json.loads(Path("data/memories.json").read_text(encoding="utf-8"))
memories = [
    Memory(item["id"], item["text"], item["importance"], item["created_turn"], item["last_used_turn"])
    for item in raw
]
print("%d memories from a conversation that has run 60 turns" % len(memories))

QUERY = "when is the board pack deadline"


def fresh(weights):
    return MemoryIndex(
        [Memory(m.id, m.text, m.importance, m.created_turn, m.last_used_turn) for m in memories],
        weights,
    )


print("\nbalanced weights, top three at three points in the conversation:")
index = fresh(Weights())
for turn in (5, 30, 60):
    top = index.ranked(QUERY, turn)[:3]
    print("  turn %2d: %s" % (turn, ", ".join("%s (%.2f)" % (m.id, s) for s, m in top)))

print("\nthe same query at turn 60 under three policies:")
policies = (
    ("balanced", Weights()),
    ("recency only", Weights(recency=1.0, importance=0.0, relevance=0.0)),
    ("importance only", Weights(recency=0.0, importance=1.0, relevance=0.0)),
)
for name, weights in policies:
    top = fresh(weights).ranked(QUERY, 60)[:3]
    print("  %-16s %s" % (name, ", ".join(m.id for _s, m in top)))

print("\nwhat has fallen below the floor at turn 60, where no query can reach it:")
for name, weights in policies:
    gone = fresh(weights).forgotten(60)
    print("  %-16s %d memories: %s" % (name, len(gone), ", ".join(m.id for m in gone) or "none"))

print("\nwhat that means:")
print("  recency only keeps the last thing said and loses the deadline that was")
print("  set at turn 2. importance only keeps the deadline and never lets go of")
print("  the early facts, even the ones that stopped mattering. The balanced")
print("  weighting is not a compromise for its own sake: it is the only one of")
print("  the three that keeps the deadline reachable without keeping everything.")
