"""Command line: what the agent would retrieve, and when."""

import argparse
import json
import sys

from .store import Memory, MemoryIndex, Weights


def load(path):
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise SystemExit("%s must hold a JSON list of memories" % path)
    return [
        Memory(
            str(item["id"]),
            str(item["text"]),
            float(item.get("importance", 5.0)),
            int(item.get("created_turn", 0)),
            int(item.get("last_used_turn", item.get("created_turn", 0))),
        )
        for item in raw
    ]


def weights_from(args):
    return Weights(
        recency=args.recency,
        importance=args.importance,
        relevance=args.relevance,
        decay=args.decay,
    )


def cmd_retrieve(args):
    index = MemoryIndex(load(args.store), weights_from(args))
    for value, memory in index.retrieve(args.query, args.turn, args.k):
        print("%.3f  %-4s %s" % (value, memory.id, memory.text))
    return 0


def cmd_decay(args):
    index = MemoryIndex(load(args.store), weights_from(args))
    turns = [int(value) for value in args.turns.split(",")]
    for turn in turns:
        print("turn %d:" % turn)
        for value, memory in index.ranked(args.query, turn)[: args.k]:
            print("  %.3f  %-4s %s" % (value, memory.id, memory.text))
        gone = index.forgotten(turn, args.threshold)
        print("  below the floor: %s" % (", ".join(memory.id for memory in gone) or "none"))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="memory-decay-index",
        description="Score agent memories by recency, importance and relevance, and see what decays out.",
    )
    subs = parser.add_subparsers(dest="command", required=True)

    def add_weights(sub):
        sub.add_argument("--recency", type=float, default=1.0)
        sub.add_argument("--importance", type=float, default=1.0)
        sub.add_argument("--relevance", type=float, default=1.0)
        sub.add_argument("--decay", type=float, default=0.97)
        sub.add_argument("--threshold", type=float, default=0.35)

    retrieve = subs.add_parser("retrieve", help="what comes back for a query at a turn")
    retrieve.add_argument("--store", required=True)
    retrieve.add_argument("--query", required=True)
    retrieve.add_argument("--turn", type=int, required=True)
    retrieve.add_argument("--k", type=int, default=5)
    add_weights(retrieve)
    retrieve.set_defaults(func=cmd_retrieve)

    decay = subs.add_parser("decay", help="the same query at several turns")
    decay.add_argument("--store", required=True)
    decay.add_argument("--query", required=True)
    decay.add_argument("--turns", default="5,30,60")
    decay.add_argument("--k", type=int, default=3)
    add_weights(decay)
    decay.set_defaults(func=cmd_decay)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
