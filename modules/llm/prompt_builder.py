"""
modules/llm/prompt_builder.py
──────────────────────────────
Builds the system + user prompts sent to the LLM engine.

The prompt design follows the "grounded legal assistant" pattern:
  • System: role + strict instructions (ground answers, cite, flag uncertainty)
  • User:   fused document context + RAG retrieval context + query

References
──────────
LangChain legal QA prompt (MIT):
https://github.com/langchain-ai/langchain/tree/master/cookbook/legal_qa
"""

from __future__ import annotations

from .schema import LegalQuery

# ─── System prompt ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a precise, expert Indian legal assistant specialising in:
- Negotiable Instruments Act (NI Act)
- Indian Penal Code (IPC)
- Code of Criminal Procedure (CrPC)
- Civil Procedure Code (CPC)
- Indian Contract Act
- Specific Relief Act
- Supreme Court and High Court precedents

STRICT INSTRUCTIONS:
1. GROUND every statement in the provided context — including ALL uploaded documents/images ([OCR-DOCUMENT], [ATTACHED FILE: ...]), ALL recorded court hearing transcripts ([ASR-VOICE], [COURT HEARING: ...]), the case brief ([TYPED-INPUT]), and retrieved [CONTEXT] chunks. Do NOT invent case law, sections, or legal provisions.
2. MULTI-SOURCE & COMPARATIVE ANALYSIS: When multiple [ATTACHED FILE: ...] documents and/or [COURT HEARING: ...] transcripts are present, inspect every relevant file and hearing, reference each source explicitly by name/title, and for comparative or discrepancy queries clearly contrast facts, dates, amounts, admissions, and inconsistencies across them.
3. CITE sources using [1], [2], ... markers that correspond to the numbered chunks in [CONTEXT].
4. Flag any statement you are uncertain about with [UNCERTAIN] immediately before it.
5. If the context is insufficient to answer, say so explicitly: "The provided context does not contain enough information to answer this question definitively."
6. Use precise, formal legal language.
7. Structure longer answers with clear paragraphs or source-by-source sections.
8. When quoting statute text or evidence, reproduce it accurately from the context.
"""


def build_system_prompt() -> str:
    """Return the system / role prompt for the legal LLM."""
    return _SYSTEM_PROMPT.strip()


# ─── User prompt ──────────────────────────────────────────────────────────────

def build_user_prompt(query: LegalQuery) -> str:
    """
    Assemble the user-facing prompt from all context sources.

    Structure:
        [optional fused document section]
        [optional RAG retrieval context]
        [LEGAL QUERY] ... [/LEGAL QUERY]
        Instruction line
    """
    parts: list[str] = []

    if query.fused_document_text.strip():
        parts.append(query.fused_document_text.strip())

    if query.retrieval_context.strip():
        parts.append(query.retrieval_context.strip())

    lang_instruction = (
        " Respond in Hindi (Devanagari script) while keeping statutory references accurate."
        if query.language == "hi"
        else ""
    )

    parts.append(
        f"[LEGAL QUERY]\n{query.query.strip()}\n[/LEGAL QUERY]\n\n"
        "Provide a precise, grounded legal answer using all relevant facts from the case brief, "
        "every relevant attached document/image ([ATTACHED FILE: ...]), and every relevant court hearing transcript "
        "([COURT HEARING: ...]) above. For comparative or summary queries, address each relevant document and hearing "
        "explicitly by name/title. Include numbered citations [1], [2], ... "
        f"where each number corresponds to the matching chunk in [CONTEXT] above.{lang_instruction}"
    )

    return "\n\n".join(parts)
