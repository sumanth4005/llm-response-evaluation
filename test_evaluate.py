import unittest

import pandas as pd

from auto_judge import consensus_coverage, llm_judge, parse_verdict
from evaluate import bootstrap_ci, categorize, load


class TestAutoJudge(unittest.TestCase):
    def test_consensus_coverage_penalizes_missing_ideas(self):
        df = pd.DataFrame({
            "qid": ["Q1"] * 3,
            "response": ["embeddings map text to vectors for similarity search",
                         "embeddings turn text into vectors used for similarity",
                         "it is a thing"],
        })
        s = consensus_coverage(df)
        self.assertGreater(s[0], s[2])
        self.assertEqual(s[2], 0.0)

    def test_parse_verdict_valid(self):
        v = parse_verdict('Sure: {"accuracy": 5, "relevance": 4, "completeness": 3, "tone": 5, "hallucination_risk": "Low"}')
        self.assertEqual(v["completeness"], 3)

    def test_parse_verdict_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            parse_verdict('{"accuracy": 9, "relevance": 4, "completeness": 3, "tone": 5, "hallucination_risk": "Low"}')

    def test_llm_judge_retries_then_succeeds(self):
        outputs = iter(["not json", '{"accuracy": 4, "relevance": 4, "completeness": 4, "tone": 4, "hallucination_risk": "Medium"}'])
        v = llm_judge("q", "a", complete=lambda p: next(outputs))
        self.assertEqual(v["hallucination_risk"], "Medium")


class TestEvaluate(unittest.TestCase):
    def test_categorize(self):
        self.assertEqual(categorize("What is few-shot prompting?"), "Prompting")
        self.assertEqual(categorize("What is a vector database?"), "RAG & retrieval")

    def test_bootstrap_ci_contains_mean(self):
        lo, hi = bootstrap_ci(pd.Series([4, 5, 5, 4, 5]).to_numpy())
        self.assertLessEqual(lo, 4.6)
        self.assertGreaterEqual(hi, 4.6)

    def test_load_flags_provenance(self):
        df = load("evaluation.xlsx")
        self.assertEqual(len(df), 150)
        self.assertIn("live, human-scored", set(df["provenance"]))


if __name__ == "__main__":
    unittest.main()
