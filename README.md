# memory-decay-index

Score an agent's memories by recency, importance and relevance, and look at what the decay policy actually forgets.

```
$ python3 demo.py
18 memories from a conversation that has run 60 turns

balanced weights, top three at three points in the conversation:
  turn  5: m02 (2.48), m01 (2.12), m05 (1.87)
  turn 30: m02 (1.99), m15 (1.80), m18 (1.73)
  turn 60: m02 (1.74), m18 (1.59), m01 (1.40)

the same query at turn 60 under three policies:
  balanced         m02, m18, m01
  recency only     m18, m17, m16
  importance only  m01, m02, m03

what has fallen below the floor at turn 60, where no query can reach it:
  balanced         13 memories: m03, m04, m05, m06, m07, m08, m09, m10, m11, m12, m13, m14, m17
  recency only     11 memories: m01, m02, m03, m04, m05, m06, m07, m08, m09, m10, m11
  importance only  5 memories: m09, m10, m11, m14, m17

what that means:
  recency only keeps the last thing said and loses the deadline that was
  set at turn 2. importance only keeps the deadline and never lets go of
  the early facts, even the ones that stopped mattering. The balanced
  weighting is not a compromise for its own sake: it is the only one of
  the three that keeps the deadline reachable without keeping everything.
```

No dependencies, no API key. Python 3.9 or newer, standard library only.

## The score, and why the weights are the whole argument

Every memory scores `w_recency * decay^age + w_importance * importance/10 + w_relevance * overlap`. The three terms are each in 0..1, so the score is in 0..3 with the default weights and memories are comparable.

The demo runs the same query at turn 60 under three weightings and gets three different agents:

- **balanced** retrieves the deadline set at turn 2, a competitor note from turn 55, and the client's name.
- **recency only** retrieves the last three things said, and the deadline from turn 2 has fallen below the floor: it is not in the top three, and `forgotten()` says no query can reach it.
- **importance only** retrieves the three highest-importance facts and forgets almost nothing, including things that stopped mattering forty turns ago.

Neither extreme is wrong in the abstract. A support agent that must never lose the order number wants importance weighting; a coding assistant that should follow the current thread wants recency. What is wrong is picking one by accident, which is what a default decay of 0.97 with equal weights does.

## What it reports

- **A ranking** for a query at a turn, with the score broken out per memory.
- **`forgotten(turn, threshold)`**: memories whose recency-plus-importance share is below a floor, meaning no query can bring them back. That is the honest definition of forgotten, and it is the number to check before claiming an agent "remembers the conversation".
- **`retrieve(..., touch=True)`**: retrieved memories have their recency reset, so what the agent uses stays available. That feedback loop is why recency weighting is sticky: the memories you retrieve are the ones you keep retrieving.

## Command line

```
$ python3 -m memindex decay --store data/memories.json --query "when is the board pack deadline" --turns 5,30,60 --k 3
turn 5:
  2.479  m02  the board pack is due friday the ninth at noon
  2.119  m01  the client is Asha Rao, operations director at Meridian
  1.867  m05  legal flagged the data residency clause in the A contract
  below the floor: none
turn 30:
  1.993  m02  the board pack is due friday the ninth at noon
  1.800  m15  she prefers a call on friday mornings
  1.733  m18  a competitor announcement is expected the same week
  below the floor: m09, m10, m11
turn 60:
  1.738  m02  the board pack is due friday the ninth at noon
```

`--recency`, `--importance`, `--relevance` and `--decay` set the weights; `--threshold` sets the floor below which a memory counts as forgotten. `retrieve` prints one ranking, `decay` prints the same query at several turns.

## Layout

```
memindex/store.py  memories, weights, the score, retrieval and the forgotten set
memindex/cli.py    retrieve and decay
data/memories.json 18 memories from a 60 turn conversation
demo.py            the run printed above
```

## Tests

```
$ python3 -m unittest discover -s tests -p 'test_*.py'
Ran 25 tests in 0.003s

OK
```

25 tests: relevance against a query, the score's three terms separately, decay monotonicity and the decay-of-one case, weight validation, ranking order and tie-breaks, retrieval touching what it returns, the forgotten set under each weighting, determinism, and the CLI.

## What it does not do

- No embeddings. Relevance is word overlap, so a memory about "the deadline" does not match a query about "when is it due". Swapping in a vector similarity is a small change to `relevance()`.
- No consolidation. Real memory systems merge related memories and summarise; here a memory is a row that either survives or fades.
- The importance score is an input, not something this tool judges. Who assigns it, and how consistently, is the part that decides whether any of this works.
- No capacity limit: nothing is evicted, memories only become unreachable. A store with a hard limit would need an eviction step on top.
