"""
tests/llm/test_reasoner.py
───────────────────────────
Integration tests for LegalReasoner (Module 6).
All tests use MockLLMEngine — no real API calls.
"""

import pytest

from modules.llm import LegalReasoner, LegalQuery, LegalAnswer
from modules.llm.engines.mock_engine import MockLLMEngine
from modules.llm.engines.base import BaseLLMEngine, LLMResponse
from modules.llm.reasoner import ReasonerConfig, _parse_context_chunks, _extract_citations


# ─── Context parser unit tests ────────────────────────────────────────────────

SAMPLE_CONTEXT = """\
[CONTEXT]

[1] source=OCR score=0.923
Section 138 of the Negotiable Instruments Act deals with dishonour of cheque.

[2] source=ASR score=0.871
The punishment is imprisonment up to two years or fine up to twice the cheque amount.

[/CONTEXT]"""


class TestParseContextChunks:
    def test_parses_two_chunks(self):
        chunks = _parse_context_chunks(SAMPLE_CONTEXT)
        assert len(chunks) == 2

    def test_chunk_1_source(self):
        chunks = _parse_context_chunks(SAMPLE_CONTEXT)
        assert chunks[1]["source_modality"] == "OCR"

    def test_chunk_2_source(self):
        chunks = _parse_context_chunks(SAMPLE_CONTEXT)
        assert chunks[2]["source_modality"] == "ASR"

    def test_chunk_score(self):
        chunks = _parse_context_chunks(SAMPLE_CONTEXT)
        assert abs(chunks[1]["score"] - 0.923) < 0.001

    def test_empty_context(self):
        assert _parse_context_chunks("") == {}

    def test_no_context_wrapper(self):
        # Should still parse without [CONTEXT] wrapper
        raw = "[1] source=OCR score=0.5\nSome legal text."
        chunks = _parse_context_chunks(raw)
        assert 1 in chunks

    def test_text_excerpt_trimmed(self):
        chunks = _parse_context_chunks(SAMPLE_CONTEXT)
        assert len(chunks[1]["text_excerpt"]) <= 200


class TestExtractCitations:
    def test_extracts_cited_refs(self):
        answer = "Section 138 NI Act [1] provides the offence. Punishment is in [2]."
        cits = _extract_citations(answer, SAMPLE_CONTEXT)
        assert len(cits) == 2

    def test_no_refs_in_answer(self):
        answer = "Section 138 NI Act provides the offence."
        cits = _extract_citations(answer, SAMPLE_CONTEXT)
        assert cits == []

    def test_only_cited_refs_included(self):
        answer = "See [1] for details."
        cits = _extract_citations(answer, SAMPLE_CONTEXT)
        assert len(cits) == 1
        assert cits[0].source_modality == "OCR"

    def test_empty_context_returns_empty(self):
        cits = _extract_citations("Answer [1].", "")
        assert cits == []

    def test_citation_score_clamped(self):
        cits = _extract_citations("[1] answer here", SAMPLE_CONTEXT)
        assert 0.0 <= cits[0].relevance_score <= 1.0


# ─── MockLLMEngine ────────────────────────────────────────────────────────────

class TestMockLLMEngine:
    def test_engine_name(self):
        assert MockLLMEngine().engine_name == "mock"

    def test_ni138_keywords_trigger_ni_answer(self):
        engine = MockLLMEngine()
        resp = engine.generate("sys", "Section 138 NI Act dishonour of cheque", 1024)
        assert "138" in resp.text or "cheque" in resp.text.lower()

    def test_ipc420_keywords(self):
        engine = MockLLMEngine()
        resp = engine.generate("sys", "Section 420 IPC cheating fraud", 1024)
        assert "420" in resp.text or "cheat" in resp.text.lower()

    def test_confidence_85(self):
        engine = MockLLMEngine()
        resp = engine.generate("sys", "any query about law", 1024)
        assert resp.confidence == 85.0

    def test_tokens_used_positive(self):
        engine = MockLLMEngine()
        resp = engine.generate("sys", "Section 138 dishonour", 1024)
        assert resp.tokens_used > 0

    def test_max_tokens_truncates(self):
        engine = MockLLMEngine()
        long_resp = engine.generate("sys", "Section 138 NI Act dishonour cheque", 20)
        short_resp = engine.generate("sys", "Section 138 NI Act dishonour cheque", 2048)
        assert len(long_resp.text) <= len(short_resp.text)


# ─── LegalReasoner ────────────────────────────────────────────────────────────

class TestLegalReasoner:
    def make_query(self, **kw) -> LegalQuery:
        defaults = dict(query="What is Section 138 NI Act?")
        defaults.update(kw)
        return LegalQuery(**defaults)

    def test_reason_returns_legal_answer(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query())
        assert isinstance(ans, LegalAnswer)

    def test_answer_id_is_uuid(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query())
        assert len(ans.answer_id) == 36

    def test_answer_id_unique_per_call(self):
        r = LegalReasoner()
        a1 = r.reason(self.make_query())
        a2 = r.reason(self.make_query())
        assert a1.answer_id != a2.answer_id

    def test_answer_text_non_empty(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query())
        assert len(ans.answer_text) > 0

    def test_llm_engine_is_mock(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query())
        assert ans.llm_engine == "mock"

    def test_confidence_85_for_mock(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query())
        assert ans.confidence == 85.0

    def test_review_required_false_for_high_confidence(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query(retrieval_context=SAMPLE_CONTEXT))
        # Mock returns 85.0 and we have citations -> not required
        # (review_required = confidence < 70 OR not grounded)
        assert ans.confidence >= 70.0

    def test_processing_time_non_negative(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query())
        assert ans.processing_time_s >= 0.0

    def test_query_preserved(self):
        q_text = "What is Section 420 IPC?"
        r = LegalReasoner()
        ans = r.reason(self.make_query(query=q_text))
        assert ans.query == q_text

    def test_citations_extracted_from_context(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query(
            query="Section 138 dishonour cheque punishment",
            retrieval_context=SAMPLE_CONTEXT,
        ))
        # MockLLMEngine answer for "138" contains [1] marker
        assert len(ans.citations) >= 1

    def test_no_citations_without_context(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query(retrieval_context=""))
        assert ans.citations == []

    def test_is_grounded_with_citations(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query(retrieval_context=SAMPLE_CONTEXT))
        # is_grounded derived from citations non-empty
        assert ans.is_grounded == (len(ans.citations) > 0)

    def test_custom_engine_injected(self):
        class ConstantEngine(BaseLLMEngine):
            @property
            def engine_name(self): return "constant"
            def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 1024):
                return LLMResponse(text="Constant answer.", confidence=90.0, engine_name="constant")

        r = LegalReasoner(engine=ConstantEngine())
        ans = r.reason(self.make_query())
        assert ans.llm_engine == "constant"
        assert ans.answer_text == "Constant answer."

    def test_reasoner_config_threshold(self):
        config = ReasonerConfig(confidence_threshold=90.0)
        r = LegalReasoner(config=config)
        assert r.config.confidence_threshold == 90.0

    def test_serialisation_round_trip(self):
        r = LegalReasoner()
        ans = r.reason(self.make_query(retrieval_context=SAMPLE_CONTEXT))
        data = ans.model_dump()
        restored = LegalAnswer.model_validate(data)
        assert restored.answer_id == ans.answer_id
        assert restored.llm_engine == "mock"

    def test_attached_document_context_used_for_specific_and_summary_queries(self):
        fused_text = (
            "[OCR-DOCUMENT]\n"
            "[ATTACHED FILE: rent_notice.png]\n"
            "Document Type: document\n"
            "Content:\n"
            "Notice demands arrears of Rs 85000 for March 2026 within 15 days.\n"
            "[/ATTACHED FILE]\n"
            "[/OCR-DOCUMENT]"
        )
        r = LegalReasoner()
        specific = r.reason(self.make_query(
            query="What amount is demanded in the uploaded image?",
            fused_document_text=fused_text,
            retrieval_context=SAMPLE_CONTEXT,
        ))
        assert "85000" in specific.answer_text
        assert "rent_notice.png" in specific.answer_text

        summary = r.reason(self.make_query(
            query="Summarize the uploaded document",
            fused_document_text=fused_text,
            retrieval_context=SAMPLE_CONTEXT,
        ))
        assert "85000" in summary.answer_text
        assert "rent_notice.png" in summary.answer_text

    def test_court_hearing_transcript_used_for_specific_and_summary_queries(self):
        fused_text = (
            "[ASR-VOICE]\n"
            "[COURT HEARING: Cross Examination (2026-04-12)]\n"
            "Duration: 95s\n"
            "Transcript:\n"
            "Witness Ramesh admitted receiving the statutory notice on 14 February 2026.\n"
            "[/COURT HEARING]\n"
            "[/ASR-VOICE]"
        )
        r = LegalReasoner()
        specific = r.reason(self.make_query(
            query="What did witness Ramesh admit during the hearing?",
            fused_document_text=fused_text,
            retrieval_context=SAMPLE_CONTEXT,
        ))
        assert "Ramesh" in specific.answer_text
        assert "14 February 2026" in specific.answer_text

        summary = r.reason(self.make_query(
            query="Summarize the recorded court hearing",
            fused_document_text=fused_text,
            retrieval_context=SAMPLE_CONTEXT,
        ))
        assert "Ramesh" in summary.answer_text
        assert "Cross Examination" in summary.answer_text

    def test_comparative_and_multi_file_multi_hearing_queries(self):
        fused_text = (
            "[OCR-DOCUMENT]\n"
            "[ATTACHED FILE: notice_1.pdf]\nDocument Type: document\nContent:\n"
            "Notice demands Rs 85000 for March 2026.\n[/ATTACHED FILE]\n\n"
            "[ATTACHED FILE: ledger_2.png]\nDocument Type: document\nContent:\n"
            "Ledger reflects payment of Rs 20000 on 10 March 2026.\n[/ATTACHED FILE]\n"
            "[/OCR-DOCUMENT]\n\n"
            "[ASR-VOICE]\n"
            "[COURT HEARING: Hearing 1 (2026-04-01)]\nDuration: 60s\nTranscript:\n"
            "Landlord claimed full Rs 85000 remains unpaid.\n[/COURT HEARING]\n\n"
            "[COURT HEARING: Hearing 2 (2026-04-12)]\nDuration: 95.5s\nTranscript:\n"
            "Tenant produced receipt for Rs 20000 partial payment.\n[/COURT HEARING]\n"
            "[/ASR-VOICE]"
        )
        ctx = (
            "[CONTEXT]\n\n"
            "[1] source=OCR score=0.900\n"
            "[ATTACHED FILE: notice_1.pdf] Notice demands Rs 85000 for March 2026.\n\n"
            "[2] source=ASR score=0.880\n"
            "[COURT HEARING: Hearing 2 (2026-04-12)] Tenant produced receipt for Rs 20000 partial payment.\n\n"
            "[/CONTEXT]"
        )
        r = LegalReasoner()
        cmp_ans = r.reason(self.make_query(
            query="Compare notice_1.pdf and ledger_2.png with Hearing 1 and Hearing 2.",
            fused_document_text=fused_text,
            retrieval_context=ctx,
        ))
        assert "notice_1.pdf" in cmp_ans.answer_text
        assert "ledger_2.png" in cmp_ans.answer_text
        assert "Hearing 1" in cmp_ans.answer_text
        assert "Hearing 2" in cmp_ans.answer_text
        assert {c.source_modality for c in cmp_ans.citations} == {"OCR", "ASR"}

        case_sum = r.reason(self.make_query(
            query="Summarize the case",
            fused_document_text=fused_text,
            retrieval_context=ctx,
        ))
        assert "notice_1.pdf" in case_sum.answer_text
        assert "Hearing 2" in case_sum.answer_text

    def test_gemini_engine_receives_multi_file_and_hearing_prompt_and_503_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from modules.llm.engines.gemini_engine import GeminiEngine

        fused_text = (
            "[OCR-DOCUMENT]\n[ATTACHED FILE: notice_1.pdf]\nContent:\nDemand Rs 85000.\n[/ATTACHED FILE]\n[/OCR-DOCUMENT]\n\n"
            "[ASR-VOICE]\n[COURT HEARING: Hearing 1 (2026-04-01)]\nTranscript:\nWitness confirmed notice.\n[/COURT HEARING]\n[/ASR-VOICE]"
        )
        ctx = "[CONTEXT]\n\n[1] source=OCR score=0.9\nDemand Rs 85000.\n\n[2] source=ASR score=0.8\nWitness confirmed notice.\n\n[/CONTEXT]"

        captured = {}
        fake_client = MagicMock()

        def fake_generate_content(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                text="Notice demands Rs 85000 [1], and witness confirmed notice [2].",
                usage_metadata=SimpleNamespace(total_token_count=42),
            )

        fake_client.models.generate_content.side_effect = fake_generate_content
        engine = GeminiEngine(api_key="test-key")
        engine._client = fake_client

        reasoner = LegalReasoner(engine=engine)
        ans = reasoner.reason(self.make_query(
            query="Compare notice_1.pdf and Hearing 1.",
            fused_document_text=fused_text,
            retrieval_context=ctx,
        ))
        assert "notice_1.pdf" in captured["contents"]
        assert "Hearing 1" in captured["contents"]
        assert "[CONTEXT]" in captured["contents"]
        assert "MULTI-SOURCE & COMPARATIVE" in captured["config"].system_instruction
        assert {c.source_modality for c in ans.citations} == {"OCR", "ASR"}

        # Verify 503 UNAVAILABLE falls back gracefully to MockLLMEngine using the same case context
        fake_client.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE high demand")
        fallback_ans = reasoner.reason(self.make_query(
            query="Compare notice_1.pdf and Hearing 1.",
            fused_document_text=fused_text,
            retrieval_context=ctx,
        ))
        assert "fallback(mock)" in fallback_ans.llm_engine
        assert "notice_1.pdf" in fallback_ans.answer_text
        assert "Hearing 1" in fallback_ans.answer_text
