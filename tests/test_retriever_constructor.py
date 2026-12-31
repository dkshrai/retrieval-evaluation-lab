"""Validate public BM25 constructor inputs, independent of fixture ingestion."""
import math
import unittest

from policybench.retrieval import Document, Retriever


class RetrieverConstructorTests(unittest.TestCase):
    def setUp(self):
        self.first = Document("A", "Alpha", "test", "first", "alpha evidence")
        self.second = Document("B", "Beta", "test", "second", "beta evidence")

    def test_duplicate_document_ids_fail_before_indexing(self):
        duplicate = Document("A", "Other", "test", "different", "different text")
        with self.assertRaisesRegex(ValueError, "unique document IDs"):
            Retriever([self.first, duplicate])

    def test_invalid_k1_rejected(self):
        for value in (-1, math.nan, math.inf, -math.inf):
            with self.subTest(k1=value):
                with self.assertRaisesRegex(ValueError, "k1"):
                    Retriever([self.first, self.second], k1=value)

    def test_invalid_b_rejected(self):
        for value in (-0.01, 1.01, math.nan, math.inf, -math.inf):
            with self.subTest(b=value):
                with self.assertRaisesRegex(ValueError, "b"):
                    Retriever([self.first, self.second], b=value)

    def test_valid_boundary_parameters_keep_scores_finite(self):
        for k1, b in ((0, 0), (0, 1), (1.5, 0), (1.5, 1)):
            with self.subTest(k1=k1, b=b):
                hits = Retriever([self.first, self.second], k1=k1, b=b).rank("alpha")
                self.assertEqual(hits[0].doc_id, "A")
                self.assertTrue(math.isfinite(hits[0].score))


if __name__ == "__main__":
    unittest.main()
