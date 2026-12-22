from __future__ import annotations

import unittest

from secure_rag import Corpus, Document, Principal, Retriever, SearchHit, ConceptHashEncoder
from secure_rag.core import bm25, reciprocal_rank_fusion
from secure_rag.evaluation import evaluate, load_fixture, ranking_metrics


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.employee = Principal("aurora", frozenset({"employee"}))
        self.finance = Principal("aurora", frozenset({"finance"}))
        self.visible = Document("doc1", "aurora", frozenset({"*"}), "Travel booking", "Book travel in advance.")
        self.restricted = Document("doc2", "aurora", frozenset({"finance"}), "Billing threshold", "Approval limit 500 credits.")
        self.other_tenant = Document("doc3", "boreal", frozenset({"*"}), "Travel", "Book travel travel travel in advance.")
        self.corpus = Corpus([self.visible, self.restricted, self.other_tenant])

    def test_authorized_scope(self):
        self.assertEqual({d.id for d in self.corpus.authorized(self.employee)}, {"doc1"})
        self.assertEqual({d.id for d in self.corpus.authorized(self.finance)}, {"doc1", "doc2"})

    def test_foreign_tenant_never_retrieved(self):
        for method in ("bm25", "vector", "hybrid"):
            hits = Retriever(self.corpus).search(self.employee, "Travel", method=method, k=3)
            self.assertEqual([h.document.id for h in hits], ["doc1"])

    def test_hidden_docs_cannot_change_rank_or_scores(self):
        extra = [Document(f"hidden{i}", "boreal", frozenset({"*"}), "Travel booking", "Travel travel travel.")
                 for i in range(25)]
        for method in ("bm25", "vector", "hybrid"):
            a = Retriever(Corpus([self.visible])).search(self.employee, "Travel booking", method=method)
            b = Retriever(Corpus([self.visible, self.restricted, self.other_tenant, *extra])).search(
                self.employee, "Travel booking", method=method)
            self.assertEqual(a, b)

    def test_encoder_receives_only_authorized_documents(self):
        class AuditEncoder:
            def __init__(self):
                self.seen = []
            def encode(self, texts):
                self.seen.extend(texts)
                return ConceptHashEncoder().encode(texts)
        encoder = AuditEncoder()
        Retriever(self.corpus, encoder).search(self.employee, "Travel", method="hybrid")
        self.assertEqual(encoder.seen, ["Travel", self.visible.searchable_text])

    def test_forged_source_cannot_escape_acl(self):
        forged = SearchHit(self.restricted, 999.)
        foreign = SearchHit(self.other_tenant, 999.)
        result = Retriever(self.corpus).answer(self.employee, "Travel", [forged, foreign])
        self.assertTrue(result.abstained)

    def test_forged_source_text_is_reloaded(self):
        counterfeit = Document("doc1", "aurora", frozenset({"*"}), "Travel", "Travel to the moon.")
        result = Retriever(self.corpus).answer(self.employee, "Travel", [SearchHit(counterfeit, 999.)])
        self.assertEqual(result.citations[0].quote, self.visible.text)
        self.assertEqual(result.citations[0].title, self.visible.title)

    def test_citation_rechecks_permissions(self):
        retriever = Retriever(self.corpus)
        hits = retriever.search(self.finance, "Billing threshold")
        self.assertTrue(hits)
        self.assertTrue(retriever.answer(self.employee, "Billing threshold", hits).abstained)

    def test_abstain_when_no_authorized_documents(self):
        outsider = Principal("unknown", frozenset({"employee"}))
        for method in ("bm25", "vector", "hybrid"):
            self.assertEqual(Retriever(self.corpus).search(outsider, "Travel", method=method), ())

    def test_duplicate_ids_and_missing_acl_rejected(self):
        with self.assertRaises(ValueError):
            Corpus([self.visible, self.visible])
        with self.assertRaises(ValueError):
            Document("bad", "aurora", frozenset(), "title", "text")

    def test_rrf_rewards_consistent_ranking(self):
        rrf = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])
        self.assertGreater(rrf["b"], rrf["a"])
        self.assertAlmostEqual(rrf["b"], 2 / 62)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a", "a"]])

    def test_bm25_exact_and_non_matching(self):
        scores = bm25("billing", [self.visible, self.restricted])
        self.assertGreater(scores["doc2"], 0)
        self.assertEqual(scores["doc1"], 0)

    def test_ranking_metrics_exact(self):
        metric = ranking_metrics(["bad", "good"], frozenset({"good"}), k=2)
        self.assertEqual(metric["recall"], 1)
        self.assertEqual(metric["precision"], .5)
        self.assertEqual(metric["mrr"], .5)
        self.assertAlmostEqual(metric["ndcg"], .6309297536)
        self.assertIsNone(ranking_metrics(["x"], frozenset(), k=2)["recall"])

    def test_benchmark_no_acl_or_quote_violations(self):
        corpus, cases = load_fixture()
        for method in ("bm25", "vector", "hybrid"):
            result = evaluate(Retriever(corpus), cases, method=method, k=3)["summary"]
            self.assertEqual(result["retrieval_acl_violations"], 0)
            self.assertEqual(result["citation_acl_violations"], 0)
            self.assertEqual(result["quote_mismatches"], 0)
            self.assertEqual(result["answerable_cases"], 24)
            self.assertEqual(result["unanswerable_cases"], 5)

    def test_stable_encoding(self):
        x = ConceptHashEncoder()
        self.assertEqual(x.encode(["laptop", "computer"]), x.encode(["laptop", "computer"]))
        self.assertEqual(x.encode(["laptop"]), x.encode(["computer"]))

    def test_role_claim_is_not_wildcard(self):
        with self.assertRaises(ValueError):
            Principal("aurora", frozenset({"*"}))


if __name__ == "__main__":
    unittest.main()
