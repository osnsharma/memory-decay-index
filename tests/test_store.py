import unittest

from memindex.store import Memory, MemoryIndex, Weights, relevance, score


def memory(mid="m1", text="the deadline is friday", importance=5.0, created=0, used=None):
    return Memory(mid, text, importance, created, created if used is None else used)


class MemoryTest(unittest.TestCase):
    def test_importance_is_bounded(self):
        with self.assertRaises(ValueError):
            Memory("m1", "text", 11.0)

    def test_a_memory_starts_unused_beyond_its_creation(self):
        self.assertEqual(memory().uses, 0)


class RelevanceTest(unittest.TestCase):
    def test_every_query_word_present_scores_one(self):
        self.assertEqual(relevance("the deadline is friday", {"deadline", "friday"}), 1.0)

    def test_half_the_query_words_scores_a_half(self):
        self.assertEqual(relevance("the deadline is friday", {"deadline", "budget"}), 0.5)

    def test_an_empty_query_scores_zero(self):
        self.assertEqual(relevance("anything", set()), 0.0)


class ScoreTest(unittest.TestCase):
    def test_an_important_memory_outscores_an_unimportant_one(self):
        weights = Weights()
        query = {"deadline"}
        self.assertGreater(
            score(memory("a", importance=9.0), query, 5, weights),
            score(memory("b", importance=1.0), query, 5, weights),
        )

    def test_recency_falls_with_turns(self):
        weights = Weights()
        item = memory(used=0)
        self.assertGreater(score(item, set(), 1, weights), score(item, set(), 40, weights))

    def test_a_recently_used_memory_comes_back(self):
        weights = Weights()
        item = memory(used=0)
        before = score(item, set(), 50, weights)
        item.last_used_turn = 49
        self.assertGreater(score(item, set(), 50, weights), before)

    def test_importance_can_be_weighted_out(self):
        weights = Weights(importance=0.0, relevance=0.0)
        self.assertAlmostEqual(score(memory(importance=10.0, used=0), set(), 10, weights), weights.decay ** 10)

    def test_a_decay_of_one_never_fades(self):
        weights = Weights(decay=1.0)
        item = memory(used=0)
        self.assertAlmostEqual(score(item, set(), 1000, weights), score(item, set(), 0, weights))

    def test_a_bad_decay_is_refused(self):
        with self.assertRaises(ValueError):
            Weights(decay=0.0)


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.index = MemoryIndex(
            [
                memory("m1", "the deadline is friday", 9.0, 1, 1),
                memory("m2", "we talked about the weather", 1.0, 2, 2),
                memory("m3", "the deadline moved to monday", 7.0, 3, 3),
            ]
        )

    def test_the_ranking_is_sorted_by_score(self):
        values = [value for value, _m in self.index.ranked("deadline", 5)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_a_duplicate_id_is_refused(self):
        with self.assertRaises(ValueError):
            self.index.add(memory("m1"))

    def test_retrieval_returns_k(self):
        self.assertEqual(len(self.index.retrieve("deadline", 5, k=2)), 2)

    def test_retrieval_marks_what_it_used(self):
        top = self.index.retrieve("deadline", 10, k=1)[0][1]
        self.assertEqual((top.last_used_turn, top.uses), (10, 1))

    def test_retrieval_can_be_asked_not_to_touch(self):
        self.index.retrieve("deadline", 10, k=1, touch=False)
        self.assertEqual(sum(m.uses for m in self.index.memories), 0)

    def test_ties_break_on_id(self):
        index = MemoryIndex([memory("b", "same", 5.0, 0, 0), memory("a", "same", 5.0, 0, 0)])
        self.assertEqual([m.id for _s, m in index.ranked("same", 0)], ["a", "b"])

    def test_forgetting_is_empty_when_everything_is_important_and_fresh(self):
        index = MemoryIndex([memory("m1", importance=9.0, used=0)])
        self.assertEqual(index.forgotten(1), [])

    def test_forgetting_catches_the_trivia_after_many_turns(self):
        index = MemoryIndex([memory("m1", "weather", importance=1.0, used=0)])
        self.assertEqual([m.id for m in index.forgotten(200)], ["m1"])

    def test_recency_weighting_forgets_what_importance_weighting_keeps(self):
        index = MemoryIndex([memory("m1", "the deadline is friday", 9.0, 1, 1)])
        recency_only = [m.id for m in index.forgotten(80, weights=Weights(recency=1.0, importance=0.0))]
        importance_only = [m.id for m in index.forgotten(80, weights=Weights(recency=0.0, importance=1.0))]
        self.assertEqual(recency_only, ["m1"])
        self.assertEqual(importance_only, [])

    def test_the_same_query_at_the_same_turn_is_deterministic(self):
        first = [m.id for _s, m in self.index.ranked("deadline", 20)]
        second = [m.id for _s, m in self.index.ranked("deadline", 20)]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
