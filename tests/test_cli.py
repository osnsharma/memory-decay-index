import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from memindex.cli import main

DATA = [
    {"id": "m1", "text": "the board pack is due friday", "importance": 9, "created_turn": 1, "last_used_turn": 1},
    {"id": "m2", "text": "we talked about the weather", "importance": 1, "created_turn": 2, "last_used_turn": 2},
]


def run(argv):
    out = io.StringIO()
    with redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class CliTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.store = Path(self.dir.name) / "memories.json"
        self.store.write_text(json.dumps(DATA), encoding="utf-8")

    def test_retrieve_prints_a_ranked_list(self):
        code, text = run(["retrieve", "--store", str(self.store), "--query", "board pack", "--turn", "5"])
        self.assertEqual(code, 0)
        self.assertIn("m1", text)
        self.assertEqual(len([line for line in text.splitlines() if line.strip()]), 2)

    def test_decay_prints_one_block_per_turn(self):
        code, text = run(
            ["decay", "--store", str(self.store), "--query", "board pack", "--turns", "5,80"]
        )
        self.assertEqual(code, 0)
        self.assertIn("turn 5:", text)
        self.assertIn("turn 80:", text)
        self.assertIn("below the floor", text)

    def test_the_weighting_can_be_changed(self):
        _code, text = run(
            ["retrieve", "--store", str(self.store), "--query", "board pack", "--turn", "80", "--recency", "0", "--importance", "1", "--relevance", "0"]
        )
        self.assertIn("m1", text)

    def test_a_file_that_is_not_a_list_is_refused(self):
        bad = Path(self.dir.name) / "bad.json"
        bad.write_text('{"memories": []}', encoding="utf-8")
        with self.assertRaises(SystemExit):
            run(["retrieve", "--store", str(bad), "--query", "x", "--turn", "1"])


if __name__ == "__main__":
    unittest.main()
