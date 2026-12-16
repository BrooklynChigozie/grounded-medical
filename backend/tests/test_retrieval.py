import os
import unittest
from unittest.mock import patch

import fitz
import httpx
import numpy as np

from app.config import EMBEDDING_MODEL
from app.embeddings.embedder import ModelUnavailable
from app.main import app
from app.retrieval.bm25_search import bm25_search
from app.retrieval.hybrid_retriever import EmbeddingModelMismatch, hybrid_retrieve
from app.retrieval.reranker import rerank
from app.retrieval.vector_store import SearchChunk, StoredDocument, get_document


def chunk(text: str, offset: int) -> SearchChunk:
    return {"text": text, "start_offset": offset, "end_offset": offset + len(text)}


class BM25Tests(unittest.TestCase):
    def test_repeated_term_helps_when_every_chunk_contains_it(self) -> None:
        once = chunk("marker x x", 0)
        twice = chunk("marker marker x", 20)
        other = chunk("marker x x", 40)
        self.assertEqual(bm25_search([once, twice, other], "marker", 2), [twice, once])

    def test_codes_decimals_and_units_are_matched_without_rewriting_source(
        self,
    ) -> None:
        near = chunk("XZ-18: 12.0 mg/dL", 0)
        exact = chunk("ＸＺ‑１７: 12.5 mg/dL", 30)
        self.assertEqual(bm25_search([near, exact], "xz-17 12.5 MG/DL", 1), [exact])
        self.assertEqual(bm25_search([near, exact], "12.5", 5), [exact])
        self.assertEqual(bm25_search([near, exact], "17", 5), [exact])

    def test_empty_queries_and_no_matches_make_no_lexical_candidates(self) -> None:
        chunks = [chunk("AS04: result pending", 0), chunk("...?", 40)]
        for query in ("???", "unrecorded"):
            with self.subTest(query=query):
                self.assertEqual(bm25_search(chunks, query, 20), [])
        self.assertEqual(bm25_search([], "AS04", 20), [])


class HybridRetrievalTests(unittest.TestCase):
    def test_fusion_rewards_both_signals_and_keeps_single_signal_candidates(
        self,
    ) -> None:
        semantic = chunk("Testing was completed yesterday.", 0)
        lexical = chunk("XZ-17 XZ-17", 50)
        shared = chunk("XZ-17 was run along with the other optional assays.", 100)
        query_embedding = np.array([1.0, 0.0], dtype=np.float32)
        with (
            patch(
                "app.retrieval.hybrid_retriever.get_document",
                return_value=StoredDocument("", EMBEDDING_MODEL),
            ),
            patch("app.retrieval.hybrid_retriever.RETRIEVAL_TOP_K", 3),
            patch(
                "app.retrieval.hybrid_retriever.embed_query",
                return_value=query_embedding,
            ),
            patch(
                "app.retrieval.hybrid_retriever.search_chunks",
                return_value=([semantic, lexical, shared], [0, 100]),
            ) as search,
        ):
            self.assertEqual(hybrid_retrieve(7, "XZ-17"), [shared, semantic, lexical])
        search.assert_called_once_with(7, query_embedding, 3)

    def test_absent_lexical_terms_leave_the_vector_order_intact(self) -> None:
        first = chunk("Specimen arrived yesterday.", 0)
        second = chunk("Collection time was unavailable.", 50)
        with (
            patch(
                "app.retrieval.hybrid_retriever.get_document",
                return_value=StoredDocument("", EMBEDDING_MODEL),
            ),
            patch("app.retrieval.hybrid_retriever.embed_query"),
            patch(
                "app.retrieval.hybrid_retriever.search_chunks",
                return_value=([first, second], [50, 0]),
            ),
        ):
            self.assertEqual(
                hybrid_retrieve(7, "unrecorded timestamp"), [second, first]
            )

    def test_embedding_model_mismatch_stops_before_computing_a_query_embedding(
        self,
    ) -> None:
        with (
            patch(
                "app.retrieval.hybrid_retriever.get_document",
                return_value=StoredDocument("", "old-embedding-model"),
            ),
            patch("app.retrieval.hybrid_retriever.embed_query") as embed,
            self.assertRaises(EmbeddingModelMismatch),
        ):
            hybrid_retrieve(7, "XZ-17")
        embed.assert_not_called()


class RerankerTests(unittest.TestCase):
    def test_reranking_preserves_offsets_and_uses_fusion_order_for_ties(self) -> None:
        first = chunk("First candidate.", 0)
        second = chunk("Second candidate.", 30)
        third = chunk("Third candidate.", 60)
        with (
            patch("app.retrieval.reranker._reranker") as load,
            patch("app.retrieval.reranker.FINAL_TOP_K", 2),
        ):
            load.return_value.predict.return_value = np.array([3.0, -1.0, 3.0])
            results = rerank("Find the result", [first, second, third])
        self.assertEqual(
            results, [{**first, "rerank_score": 3.0}, {**third, "rerank_score": 3.0}]
        )
        self.assertNotIn("rerank_score", first)
        load.return_value.predict.assert_called_once_with(
            [("Find the result", item["text"]) for item in (first, second, third)],
            show_progress_bar=False,
        )

    def test_invalid_scores_fail_before_building_the_api_response(self) -> None:
        candidates = [chunk("First candidate.", 0), chunk("Second candidate.", 30)]
        with patch("app.retrieval.reranker._reranker") as load:
            for scores in (
                np.array([0.5]),
                np.array([[0.1, 0.2], [0.3, 0.4]]),
                np.array([0.5, np.nan]),
            ):
                with self.subTest(scores=scores):
                    load.return_value.predict.return_value = scores
                    with self.assertRaises(ModelUnavailable):
                        rerank("Find the result", candidates)

    def test_empty_shortlist_avoids_loading_the_cross_encoder(self) -> None:
        with patch("app.retrieval.reranker._reranker") as load:
            self.assertEqual(rerank("Find the result", []), [])
        load.assert_not_called()


@unittest.skipUnless(
    os.getenv("RUN_RETRIEVAL_INTEGRATION") == "1",
    "requires a dedicated retrieval test database and local model weights",
)
class RetrievalIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.assertTrue(
            os.getenv("DATABASE_URL"), "set DATABASE_URL to a dedicated test database"
        )
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
        )

    async def upload_pages(self, filename: str, *pages: str) -> int:
        with fitz.open() as document:
            for page_text in pages:
                document.new_page().insert_text((48, 72), page_text)
            data = document.tobytes()
        uploaded = await self.client.post(
            "/upload", files={"file": (filename, data, "application/pdf")}
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        return uploaded.json()["document_id"]

    async def test_search_ranks_evidence_and_returns_exact_offsets_for_one_document(
        self,
    ) -> None:
        document_id = await self.upload_pages(
            "week-two-report.pdf",
            "LABORATORY RESULTS\nAssay XZ-17: 12.5 mg/dL.\nAssay XZ-18: 6.1 mg/dL.",
            "SPECIMEN HANDLING\nThe collection time was unavailable.\n"
            "The sample was stored at room temperature.",
            "IMAGING NOTE\nNo pleural fluid was visible in the included images.",
            "HISTORY\nPrevious records did not include an XZ-17 result.",
        )
        await self.upload_pages("different-report.pdf", "Assay XZ-17: 99.8 mg/dL.")
        original = get_document(document_id).full_text

        for query, evidence in (
            ("What measured value is recorded for assay XZ-17?", "12.5 mg/dL"),
            (
                "At what time was the sample taken?",
                "The collection time was unavailable.",
            ),
            (
                "What does the note say about fluid around the lungs?",
                "No pleural fluid was visible",
            ),
        ):
            with self.subTest(query=query):
                response = await self.client.post(
                    "/search", json={"document_id": document_id, "query": query}
                )
                self.assertEqual(response.status_code, 200, response.text)
                results = response.json()["results"]
                self.assertTrue(results)
                self.assertIn(evidence, results[0]["text"])
                scores = [result["rerank_score"] for result in results]
                self.assertEqual(scores, sorted(scores, reverse=True))
                for result in results:
                    self.assertEqual(
                        original[result["start_offset"] : result["end_offset"]],
                        result["text"],
                    )
                    self.assertNotIn("99.8", result["text"])

    async def test_search_returns_404_for_unknown_document(self) -> None:
        response = await self.client.post(
            "/search", json={"document_id": 2**63 - 1, "query": "test"}
        )
        self.assertEqual(response.status_code, 404, response.text)
