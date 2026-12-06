"""
tests/api/test_e2e_pipeline.py
──────────────────────────────
FastAPI TestClient end-to-end tests for the LegalAI backend pipeline:
  OCR (.txt / .docx) -> Fusion -> RAG (ingest replace + query) -> LLM -> Response
Verifies:
  1. OCR .docx and .txt schema compliance (OCRBlock, DocumentMetadata, error handling)
  2. Fusion preserves [ATTACHED FILE: ...] & [COURT HEARING: ...] tags, filenames, and lines
  3. RAG chunking + retrieval returns both OCR and ASR chunks
  4. Per-case collection isolation (zero cross-case leakage) and replace_collection=True
  5. Specific, comparative, and summary queries across multi-file / multi-hearing prompts
"""

from __future__ import annotations

import io
import uuid

import docx
import pytest
from fastapi.testclient import TestClient

import api.llm_router as llm_router
from api.main import app
from api.rag_router import _get_pipeline
from modules.llm import LegalReasoner
from modules.llm.engines.mock_engine import MockLLMEngine
from modules.ocr.schema import OCRResult

client = TestClient(app)


@pytest.fixture(autouse=True)
def _use_mock_llm_reasoner():
    """Ensure API E2E tests run deterministically offline with MockLLMEngine."""
    prev = llm_router._reasoner
    llm_router._reasoner = LegalReasoner(engine=MockLLMEngine())
    try:
        yield
    finally:
        llm_router._reasoner = prev


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


# ─── 1. OCR Router (.txt / .docx) ─────────────────────────────────────────────

class TestOCRTextAndDocx:
    def test_ocr_txt_upload_schema_and_bom(self):
        raw = "\ufeffNotice under Section 138 NI Act.\r\nDemand Rs 450000 within 15 days."
        resp = client.post(
            "/api/v1/ocr/process",
            files={"file": ("demand_notice.txt", raw.encode("utf-8"), "text/plain")},
        )
        assert resp.status_code == 200
        parsed = OCRResult.model_validate(resp.json())
        assert "Section 138 NI Act" in parsed.full_text
        assert len(parsed.blocks) == 1
        assert parsed.blocks[0].bbox is None
        assert parsed.blocks[0].page == 1

    def test_ocr_empty_txt_returns_empty_blocks(self):
        resp = client.post(
            "/api/v1/ocr/process",
            files={"file": ("empty.txt", b"   ", "text/plain")},
        )
        assert resp.status_code == 200
        parsed = OCRResult.model_validate(resp.json())
        assert parsed.blocks == []

    def test_ocr_markdown_upload(self):
        resp = client.post(
            "/api/v1/ocr/process",
            files={"file": ("notes.md", b"# Hearing Notes\nClause 4 applies.", "text/markdown")},
        )
        assert resp.status_code == 200
        parsed = OCRResult.model_validate(resp.json())
        assert "Clause 4 applies." in parsed.full_text

    def test_ocr_docx_extracts_paragraphs_and_tables(self):
        payload = _make_docx_bytes(
            paragraphs=[
                "THIS AGREEMENT is made on 15 January 2025 in Delhi.",
                "Vendor shall deliver goods within 30 days.",
            ],
            table_rows=[
                ["Invoice No", "Amount"],
                ["INV-2025-09", "Rs 850000"],
            ],
        )
        resp = client.post(
            "/api/v1/ocr/process",
            files={
                "file": (
                    "Master_Agreement.docx",
                    payload,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert resp.status_code == 200
        parsed = OCRResult.model_validate(resp.json())
        assert "Vendor shall deliver goods" in parsed.full_text
        assert "INV-2025-09" in parsed.full_text
        assert "Rs 850000" in parsed.full_text
        assert len(parsed.blocks) == 4
        assert parsed.metadata.doc_type == "contract"

    def test_ocr_corrupt_docx_returns_422_cleanly(self):
        resp = client.post(
            "/api/v1/ocr/process",
            files={
                "file": (
                    "broken.docx",
                    b"not-a-valid-zip-docx-content",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert resp.status_code == 422


# ─── 2. Full End-to-End Case Chat Pipeline ────────────────────────────────────

class TestEndToEndCasePipeline:
    def _build_case_alpha_fusion_payload(self, include_bank_memo: bool = True) -> dict:
        doc_blocks = [
            "[ATTACHED FILE: Statutory_Demand_Notice_Sec138.pdf]\n"
            "Document Type: document\n"
            "Content:\n"
            "Demand Notice dated 22 January 2025 demands Rs 4500000 from Zenith Logistics Ltd within 15 days.\n"
            "[/ATTACHED FILE]"
        ]
        if include_bank_memo:
            doc_blocks.append(
                "[ATTACHED FILE: Bank_Return_Memo_Insufficient_Funds.png]\n"
                "Document Type: document\n"
                "Content:\n"
                "State Bank of India Return Memo Code 01: Funds Insufficient for Cheque No 492104.\n"
                "[/ATTACHED FILE]"
            )
        ocr_full_text = (
            "[CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES]\n"
            + "\n\n".join(doc_blocks)
            + "\n[/CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES]"
        )

        asr_transcript = (
            "[HEARING TRANSCRIPTS]\n"
            "[COURT HEARING: Preliminary Appearance (2025-02-10)]\n"
            "Duration: 142s\n"
            "Transcript:\n"
            "Complainant counsel submitted postal receipt for Statutory Demand Notice.\n"
            "[/COURT HEARING]\n\n"
            "[COURT HEARING: Cross Examination (2025-03-01)]\n"
            "Duration: 95.5s\n"
            "Transcript:\n"
            "Witness Ramesh admitted receiving demand notice on 25 January 2025 but claimed cheque was only security.\n"
            "[/COURT HEARING]\n"
            "[/HEARING TRANSCRIPTS]"
        )

        typed_brief = (
            "[CASE BRIEF: Alpha Corp v. Zenith Logistics]\n"
            "Case No: CC/1042/2025\n"
            "Court: High Court of Delhi\n"
            "Parties: Alpha Technologies Pvt. Ltd. (Complainant) vs. Zenith Logistics Ltd. (Accused)\n"
            "Facts: Cheque No 492104 for Rs 4500000 dishonoured.\n"
            "Relief Sought: Conviction and compensation under Section 138 NI Act."
        )

        return {
            "ocr_result": {
                "document_id": "ocr-alpha-1",
                "source": "OCR",
                "language": "en",
                "pages": 2,
                "full_text": ocr_full_text,
                "blocks": [],
                "metadata": {},
                "processing_time_s": 0.01,
                "low_confidence_pages": [],
            },
            "asr_result": {
                "document_id": "asr-alpha-1",
                "source": "ASR",
                "language": "en",
                "language_probability": 1.0,
                "duration_s": 237.5,
                "transcript": asr_transcript,
                "segments": [
                    {
                        "segment_id": 0,
                        "start_s": 0.0,
                        "end_s": 237.5,
                        "text": asr_transcript,
                        "confidence": 95.0,
                        "no_speech_prob": 0.0,
                        "review_required": False,
                        "asr_engine": "whisper",
                        "language": "en",
                    }
                ],
                "intent": "narration",
                "processing_time_s": 0.01,
                "low_confidence_segments": 0,
            },
            "typed_text": typed_brief,
        }

    def _run_chat_turn(self, collection: str, fusion_payload: dict, query: str) -> dict:
        fuse_resp = client.post("/api/v1/fusion/fuse", json=fusion_payload)
        assert fuse_resp.status_code == 200
        fused = fuse_resp.json()

        ingest_resp = client.post(
            f"/api/v1/rag/ingest?collection={collection}&replace_collection=true",
            json={**fused, "collection": collection, "replace_collection": True},
        )
        assert ingest_resp.status_code == 201

        rag_resp = client.post(
            "/api/v1/rag/query",
            json={"query": query, "top_k": 8, "collection": collection},
        )
        assert rag_resp.status_code == 200
        retrieval = rag_resp.json()

        retrieval_context = "\n\n".join(
            f"[{i + 1}] source={c['source_modality']} score={c.get('score', 0.0):.3f}\n{c['text']}"
            for i, c in enumerate(retrieval["chunks"])
        )
        if retrieval_context:
            retrieval_context = f"[CONTEXT]\n\n{retrieval_context}\n\n[/CONTEXT]"

        llm_resp = client.post(
            "/api/v1/llm/reason",
            json={
                "query": query,
                "fused_document_text": fused["fused_text"],
                "retrieval_context": retrieval_context,
                "language": "en",
                "detected_intent": fused["detected_intent"],
            },
        )
        assert llm_resp.status_code == 200
        answer = llm_resp.json()

        fmt_resp = client.post(
            "/api/v1/response/format",
            json={**answer, "format": "markdown"},
        )
        assert fmt_resp.status_code == 200

        return {
            "fused": fused,
            "ingest": ingest_resp.json(),
            "retrieval": retrieval,
            "answer": answer,
            "formatted": fmt_resp.json(),
        }

    def test_fusion_preserves_filenames_tags_and_multiline_brief(self):
        payload = self._build_case_alpha_fusion_payload()
        resp = client.post("/api/v1/fusion/fuse", json=payload)
        assert resp.status_code == 200
        fused_text = resp.json()["fused_text"]

        # Exact filenames preserved without '. pdf' space injection
        assert "[ATTACHED FILE: Statutory_Demand_Notice_Sec138.pdf]" in fused_text
        assert "[ATTACHED FILE: Bank_Return_Memo_Insufficient_Funds.png]" in fused_text
        assert "[COURT HEARING: Preliminary Appearance (2025-02-10)]" in fused_text
        assert "[COURT HEARING: Cross Examination (2025-03-01)]" in fused_text
        # Newlines preserved so brief metadata lines don't get glued together
        assert "\nRelief Sought: Conviction and compensation" in fused_text

    def test_short_blocks_preserved_by_default(self):
        resp = client.post(
            "/api/v1/fusion/fuse",
            json={
                "ocr_result": {
                    "source": "OCR",
                    "language": "en",
                    "pages": 1,
                    "full_text": "OK",
                    "blocks": [],
                    "metadata": {},
                    "processing_time_s": 0.01,
                },
                "typed_text": "No",
            },
        )
        assert resp.status_code == 200
        fused = resp.json()
        sources = {m["source"] for m in fused["modalities"]}
        assert sources == {"OCR", "TYPED"}

    def test_e2e_rag_retrieves_ocr_and_asr_and_llm_answers_all_query_types(self):
        coll_alpha = f"case_alpha_{uuid.uuid4().hex[:8]}"
        coll_beta = f"case_beta_{uuid.uuid4().hex[:8]}"
        pipeline = _get_pipeline()

        try:
            alpha_payload = self._build_case_alpha_fusion_payload(include_bank_memo=True)

            # 1. Specific document query
            res_doc = self._run_chat_turn(
                coll_alpha,
                alpha_payload,
                "What does Bank_Return_Memo_Insufficient_Funds.png state about the cheque?",
            )
            modalities = {c["source_modality"] for c in res_doc["retrieval"]["chunks"]}
            assert "OCR" in modalities
            assert "ASR" in modalities
            assert "Funds Insufficient" in res_doc["formatted"]["answer"]
            assert res_doc["answer"]["is_grounded"] is True

            # 2. Specific hearing query
            res_hr = self._run_chat_turn(
                coll_alpha,
                alpha_payload,
                "What did witness Ramesh admit in the Cross Examination hearing?",
            )
            assert "25 January 2025" in res_hr["formatted"]["answer"]
            assert any(c["source_modality"] == "ASR" for c in res_hr["answer"]["citations"])

            # 3. Comparative query across OCR doc and ASR hearing
            res_cmp = self._run_chat_turn(
                coll_alpha,
                alpha_payload,
                "Compare Statutory_Demand_Notice_Sec138.pdf with the Cross Examination court hearing transcript.",
            )
            cmp_ans = res_cmp["formatted"]["answer"]
            assert "Statutory_Demand_Notice_Sec138.pdf" in cmp_ans
            assert "Cross Examination" in cmp_ans
            assert "4500000" in cmp_ans
            assert "Ramesh" in cmp_ans
            cited_mods = {c["source_modality"] for c in res_cmp["answer"]["citations"]}
            assert "OCR" in cited_mods and "ASR" in cited_mods

            # 4. Summary query covering brief + multiple files + multiple hearings
            res_sum = self._run_chat_turn(
                coll_alpha,
                alpha_payload,
                "Summarize the case including all documents and hearing transcripts.",
            )
            sum_ans = res_sum["formatted"]["answer"]
            assert "Statutory_Demand_Notice_Sec138.pdf" in sum_ans
            assert "Bank_Return_Memo_Insufficient_Funds.png" in sum_ans
            assert "Preliminary Appearance" in sum_ans
            assert "Cross Examination" in sum_ans

            # 5. Isolated collections: Case Beta must not leak into Case Alpha or vice-versa
            beta_payload = {
                "ocr_result": {
                    "source": "OCR",
                    "language": "en",
                    "pages": 1,
                    "full_text": (
                        "[ATTACHED FILE: Lease_Deed_Mumbai.pdf]\n"
                        "Document Type: document\n"
                        "Content:\n"
                        "Commercial lease for Bandra West office valued at Rs 12000000.\n"
                        "[/ATTACHED FILE]"
                    ),
                    "blocks": [],
                    "metadata": {},
                    "processing_time_s": 0.01,
                },
                "typed_text": "[CASE BRIEF: State v. Rajesh Verma]\nCase No: CR/512/2024\nOffences: Section 420 IPC.",
            }
            res_beta = self._run_chat_turn(
                coll_beta,
                beta_payload,
                "What does Lease_Deed_Mumbai.pdf say?",
            )
            beta_texts = " ".join(c["text"] for c in res_beta["retrieval"]["chunks"])
            assert "Bandra West" in beta_texts
            assert "Zenith Logistics" not in beta_texts
            assert "Ramesh" not in beta_texts

            # 6. replace_collection=true removes deleted file from Case Alpha
            alpha_updated = self._build_case_alpha_fusion_payload(include_bank_memo=False)
            res_replaced = self._run_chat_turn(
                coll_alpha,
                alpha_updated,
                "What happened with the cheque and notice?",
            )
            alpha_texts = " ".join(c["text"] for c in res_replaced["retrieval"]["chunks"])
            assert "Bank_Return_Memo_Insufficient_Funds" not in alpha_texts
            assert "Statutory_Demand_Notice_Sec138.pdf" in alpha_texts
        finally:
            pipeline.clear(coll_alpha)
            pipeline.clear(coll_beta)


# ─── 3. HTR Router Caching & Endpoint ─────────────────────────────────────────

class TestHTRRouter:
    def test_htr_reader_cached_by_config(self):
        import api.htr_router as htr_router

        with htr_router._cache_lock:
            htr_router._reader_cache.clear()
            htr_router._reader_locks.clear()

        r1, lock1 = htr_router.get_cached_reader("en", "heuristic", "base", True)
        r2, lock2 = htr_router.get_cached_reader("en", "heuristic", "base", True)
        r3, _ = htr_router.get_cached_reader("hi", "heuristic", "base", True)

        assert r1 is r2
        assert lock1 is lock2
        assert r1 is not r3

    def test_htr_process_endpoint_uses_cached_reader_and_returns_result(self):
        import cv2
        import numpy as np
        import api.htr_router as htr_router
        from modules.htr.engines.base import HTREngine, RegionRecognition
        from modules.htr.reader import HandwritingReader, ReaderConfig
        from modules.htr.schema import HTRResult

        class StubHTREngine(HTREngine):
            @property
            def engine_name(self) -> str:
                return "mock"

            def recognize(self, image: np.ndarray, lang: str = "en") -> RegionRecognition:
                return RegionRecognition(text="Handwritten clause 7", confidence=91.0, language=lang)

        img = np.full((300, 400, 3), 255, dtype=np.uint8)
        cv2.polylines(img, [np.array([[30, 80], [120, 65], [220, 90], [320, 75]], dtype=np.int32)], False, (10, 10, 10), 4)
        ok, buf = cv2.imencode(".png", img)
        assert ok

        key = ("en", "heuristic", "base", True)
        with htr_router._cache_lock:
            prev_reader = htr_router._reader_cache.get(key)
            prev_lock = htr_router._reader_locks.get(key)
            htr_router._reader_cache[key] = HandwritingReader(
                config=ReaderConfig(language="en", enable_spellcheck=False),
                engine=StubHTREngine(),
            )
            import threading
            htr_router._reader_locks[key] = threading.Lock()

        try:
            resp = client.post(
                "/api/v1/htr/process",
                files={"file": ("handwritten_note.png", buf.tobytes(), "image/png")},
            )
            assert resp.status_code == 200
            parsed = HTRResult.model_validate(resp.json())
            assert parsed.source == "HTR"
            assert parsed.input_type == "image"

            # Unsupported extension returns 422 cleanly
            bad_resp = client.post(
                "/api/v1/htr/process",
                files={"file": ("note.txt", b"hello", "application/octet-stream")},
            )
            assert bad_resp.status_code == 422
        finally:
            with htr_router._cache_lock:
                if prev_reader is not None:
                    htr_router._reader_cache[key] = prev_reader
                    htr_router._reader_locks[key] = prev_lock
                else:
                    htr_router._reader_cache.pop(key, None)
                    htr_router._reader_locks.pop(key, None)
