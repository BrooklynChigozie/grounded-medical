import os
import unittest
from contextlib import closing
from unittest.mock import patch

import fitz
import httpx
import numpy as np
import psycopg2

from app.chunking.chunker import Chunk, chunk_text
from app.config import DATABASE_URL
from app.main import app
from app.retrieval.vector_store import get_document, insert_document


def synthetic_pdf(*, scanned: bool = False) -> bytes:
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text(
            (48, 76), "SYNTHETIC DEMO REPORT\n\nTEST ALPHA: 12 units/L", fontsize=18
        )

        if scanned:
            with fitz.open() as scan_source:
                source = scan_source.new_page()
                source.insert_text(
                    (48, 76), "SPECIMEN VOLUME NOT RECORDED", fontsize=18
                )
                image = source.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
            image_page = document.new_page()
            image_page.insert_image(image_page.rect, stream=image)

        return document.tobytes()


class BackendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
        )

    async def test_health_and_explanation_routes_are_mounted(self) -> None:
        health = await self.client.get("/health")
        self.assertEqual(health.json(), {"status": "ok"})
        schema = await self.client.get("/openapi.json")
        routes = {"/upload", "/search", "/explain", "/documents/{document_id}/explain"}
        self.assertTrue(routes <= schema.json()["paths"].keys())

    async def test_upload_rejects_non_pdf_and_corrupt_pdf(self) -> None:
        for filename, status in (("report.txt", 400), ("report.pdf", 422)):
            response = await self.client.post(
                "/upload", files={"file": (filename, b"invalid")}
            )
            self.assertEqual(response.status_code, status)

    async def test_search_validates_query_and_document_id(self) -> None:
        for body in (
            {"query": " ", "document_id": 1},
            {"query": "valid", "document_id": 2**63},
            {"query": "valid", "document_id": 0},
        ):
            response = await self.client.post("/search", json=body)
            self.assertEqual(response.status_code, 422)

    async def test_mixed_pdf_uses_ocr_only_for_scanned_page_and_keeps_offsets(
        self,
    ) -> None:
        with (
            patch(
                "app.pipeline.ocr_page", return_value="Synthetic scanned text"
            ) as ocr,
            patch("app.pipeline.embed_texts", return_value=None),
            patch("app.pipeline.insert_document", return_value=12) as insert,
        ):
            response = await self.client.post(
                "/upload", files={"file": ("mixed.pdf", synthetic_pdf(scanned=True))}
            )
        self.assertEqual(response.json(), {"document_id": 12, "filename": "mixed.pdf"})
        ocr.assert_called_once()
        _, text, pages, chunks, _ = insert.call_args.args
        self.assertIn(
            "12 units/L", text[pages[0]["start_offset"] : pages[0]["end_offset"]]
        )
        self.assertEqual(
            text[pages[1]["start_offset"] : pages[1]["end_offset"]],
            "Synthetic scanned text",
        )
        for chunk in chunks:
            self.assertEqual(text[chunk.start_offset : chunk.end_offset], chunk.text)


class ChunkingTests(unittest.TestCase):
    def test_overlapping_chunks_keep_exact_character_offsets(self) -> None:
        text = " Café 12 units/L. " * 100
        pages = [
            {
                "page_number": 1,
                "start_offset": 0,
                "end_offset": len(text),
                "has_text": True,
            }
        ]
        chunks = chunk_text(text, pages)
        self.assertGreater(len(chunks), 1)
        self.assertLess(chunks[1].start_offset, chunks[0].end_offset)
        for chunk in chunks:
            self.assertEqual(text[chunk.start_offset : chunk.end_offset], chunk.text)


@unittest.skipUnless(
    os.getenv("RUN_BACKEND_INTEGRATION") == "1",
    "requires a dedicated test database, Tesseract and local LLM",
)
class BackendIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.assertTrue(
            os.getenv("DATABASE_URL"), "set DATABASE_URL to a dedicated test database"
        )
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
        )

    async def test_pdf_upload_ocr_search_and_local_explanation(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "local"}):
            uploaded = await self.client.post(
                "/upload",
                files={
                    "file": (
                        "synthetic.pdf",
                        synthetic_pdf(scanned=True),
                        "application/pdf",
                    )
                },
            )
            self.assertEqual(uploaded.status_code, 200, uploaded.text)
            document_id = uploaded.json()["document_id"]
            original = get_document(document_id).full_text
            self.assertIn("SPECIMEN VOLUME NOT RECORDED", original)
            self.assertIn("12 units/L", original)

            search = await self.client.post(
                "/search",
                json={
                    "document_id": document_id,
                    "query": "What is the test alpha result?",
                },
            )
            self.assertEqual(search.status_code, 200, search.text)
            results = search.json()["results"]
            self.assertTrue(results)
            self.assertIn("12 units/L", results[0]["text"])
            for result in results:
                self.assertEqual(
                    original[result["start_offset"] : result["end_offset"]],
                    result["text"],
                )
                self.assertIsInstance(result["rerank_score"], float)

            explained = await self.client.post(f"/documents/{document_id}/explain")
            self.assertEqual(explained.status_code, 200, explained.text)
            self.assertTrue(explained.json()["sections"])
            self.assertEqual(explained.json()["verification_status"], "unverified")
            missing = await self.client.post(f"/documents/{2**63 - 1}/explain")
            self.assertEqual(missing.status_code, 404)

    def test_document_insert_rolls_back_if_chunk_insert_fails(self) -> None:
        filename = "test-atomic-insert.pdf"
        with self.assertRaises(psycopg2.errors.CheckViolation):
            insert_document(
                filename,
                "synthetic",
                [
                    {
                        "page_number": 1,
                        "start_offset": 0,
                        "end_offset": 9,
                        "has_text": True,
                    }
                ],
                [Chunk("synthetic", 0, 99)],
                np.array([[1.0, 0.0]], dtype=np.float32),
            )

        with (
            closing(psycopg2.connect(DATABASE_URL)) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT count(*) FROM documents WHERE filename = %s", (filename,)
            )
            self.assertEqual(cursor.fetchone(), (0,))
