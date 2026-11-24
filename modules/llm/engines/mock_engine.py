"""
modules/llm/engines/mock_engine.py
────────────────────────────────────
Enhanced Legal Knowledge Engine for Indian Law.

Covers major Indian statutes, acts, constitutional provisions, bail law,
juvenile justice, contract law, criminal law, and procedural codes.
"""

from __future__ import annotations

import re
from .base import BaseLLMEngine, LLMResponse

_LEGAL_KNOWLEDGE_BASE = [
    # Juvenile Justice Act (Minors / Under 18)
    {
        "keywords": ["minor", "kid", "child", "under 18", "juvenile", "juvenile justice", "jj act", "delinquent", "age of majority"],
        "answer": """Under Indian law, offences committed by persons under the age of 18 are governed by the Juvenile Justice (Care and Protection of Children) Act, 2015 (JJ Act) [1].

Key Legal Principles and Framework:
1. Definition of Child: Under Section 2(12) and 2(35) of the JJ Act, a person who has not completed 18 years of age is a 'child in conflict with law' [1].
2. Age Determination: Section 94 requires ossification or matriculation certificate inquiry to determine juvenile status on the date of offence (Rishipal Singh Solanki v. State of U.P., 2021) [1].
3. Categorization of Offences:
   - Petty Offences: Max punishment up to 3 years.
   - Serious Offences: Punishment between 3 to 7 years.
   - Heinous Offences: Min punishment of 7 years or more (e.g. murder, rape) [1].
4. Children in the Age Group 16-18 Years (Section 15):
   - For heinous offences, the Juvenile Justice Board (JJB) conducts a preliminary assessment of mental and physical capacity to commit the offence and understand consequences.
   - If the Board determines trial as an adult is warranted, the case is transferred to the Children's Court (Sessions Court) [1].
5. Punishment Restrictions (Section 21):
   - No child in conflict with law can be sentenced to death or life imprisonment without possibility of release [1].
   - Maximum institutional detention in a Special Home is up to 3 years for reformation and rehabilitation [1].""",
    },
    # Negotiable Instruments Act (Cheques / Sec 138)
    {
        "keywords": ["138", "cheque", "dishonour", "dishonor", "insufficient", "bounced", "ni act"],
        "answer": """Section 138 of the Negotiable Instruments Act, 1881 criminalizes the dishonour of cheques for insufficiency of funds or exceeding arrangements [1].

Key Elements of the Offence:
1. Drawing of the Cheque: The cheque must be issued on an account maintained by the drawer for discharge, in whole or in part, of any legally enforceable debt or liability [1].
2. Presentation: The cheque must be presented to the bank within its validity period (3 months) [1].
3. Dishonour & Memo: Return of the cheque unpaid by the drawee bank with reasons such as 'Funds Insufficient' or 'Account Closed' [1].
4. Statutory Notice: The payee must make a demand for payment by giving a notice in writing to the drawer within 30 days of receipt of information regarding dishonour [1].
5. Grace Period: The drawer fails to make payment within 15 days of the receipt of the notice [1].

Punishment:
Imprisonment for a term which may extend to two years, or with a fine which may extend to twice the amount of the cheque, or with both [1].

Legal Presumptions:
Under Section 139 of the NI Act, there is a statutory presumption in favour of the holder that the cheque was issued for the discharge of a debt or liability (Bir Singh v. Mukesh Kumar, 2019) [1].""",
    },
    # Indian Penal Code / Bharatiya Nyaya Sanhita - Cheating
    {
        "keywords": ["420", "cheat", "cheating", "fraud", "fraudulent", "deceive", "inducement", "breach of trust", "406"],
        "answer": """Section 420 of the Indian Penal Code (IPC) penalizes Cheating and dishonestly inducing delivery of property [1].

Ingredients of Section 420 IPC:
1. Deception: There must be fraudulent or dishonest deception of any person [1].
2. Inducement: By such deception, the victim is dishonestly induced to deliver any property, or consent that any person shall retain any property, or make, alter, or destroy the whole or any part of a valuable security [1].
3. Mens Rea from Inception: A critical requirement affirmed by the Supreme Court (Hridaya Ranjan Prasad Verma v. State of Bihar) is that dishonest or fraudulent intention must exist at the time of making the promise or entering into the transaction. Mere subsequent failure to perform an obligation is a breach of contract and does not amount to cheating [1].

Punishment:
Imprisonment of either description for a term which may extend to seven years, and shall also be liable to fine [1]. Compoundable with the permission of the court under Section 320 CrPC.""",
    },
    # Bail and Anticipatory Bail
    {
        "keywords": ["bail", "anticipatory bail", "438", "437", "439", "arrest", "custody"],
        "answer": """Bail provisions under the Code of Criminal Procedure (CrPC), 1973 (and BNSS, 2023) govern pre-trial release and liberty [1].

1. Anticipatory Bail (Section 438 CrPC):
- Any person who has reason to believe that they may be arrested on an accusation of having committed a non-bailable offence may apply to the High Court or Court of Session for a direction that in the event of arrest, they shall be released on bail [1].
- Principles: Governed by the Constitution Bench ruling in Sushila Aggarwal v. State (NCT of Delhi), 2020. Anticipatory bail is not necessarily time-bound and can continue until the conclusion of trial unless specific circumstances warrant limitation [1].

2. Regular Bail (Section 437 & 439 CrPC):
- Section 437 empowers Magistrates to grant bail in non-bailable offences with conditions.
- Section 439 gives special discretionary powers to the High Court and Sessions Court.
- Primary considerations include: nature of offence, severity of punishment, likelihood of absconding, tampering with evidence, and criminal antecedents (Arnesh Kumar v. State of Bihar) [1].""",
    },
    # FIR and Police Investigation
    {
        "keywords": ["fir", "154", "police", "investigation", "quash", "482", "cognizable"],
        "answer": """Section 154 of the Code of Criminal Procedure mandates registration of a First Information Report (FIR) for cognizable offences [1].

Key Principles:
1. Mandatory Registration: In Lalita Kumari v. Govt. of U.P. (2014), the Supreme Court ruled that registration of an FIR is mandatory under Section 154 if the information discloses the commission of a cognizable offence, and no preliminary inquiry is permissible in such situations [1].
2. Quashing of FIR (Section 482 CrPC):
- The High Court holds inherent powers under Section 482 to quash an FIR to prevent abuse of the process of any court or to secure the ends of justice (State of Haryana v. Bhajan Lal) [1].
- Grounds include: allegations even if taken at face value do not prima facie constitute any offence, or where the dispute is predominantly of a civil nature.""",
    },
    # Contract Law & Commercial Disputes
    {
        "keywords": ["contract", "agreement", "breach", "damages", "liquidated damages", "specific performance", "force majeure", "73", "74"],
        "answer": """Remedies for Breach of Contract under the Indian Contract Act, 1872 [1].

1. Compensation for Loss or Damage (Section 73):
- The party who suffers from breach is entitled to receive compensation for any loss or damage naturally arising in the usual course of things. Remote or indirect losses are not compensable (Hadley v. Baxendale rule) [1].

2. Liquidated Damages & Penalty (Section 74):
- Where a sum is named in the contract as the amount to be paid in case of breach, the party is entitled to receive reasonable compensation not exceeding the penalty amount, whether or not actual damage is proved (Kailash Nath Associates v. DDA, 2015) [1].

3. Specific Performance:
- Under the Specific Relief (Amendment) Act, 2018, specific performance is no longer discretionary; it is mandatory unless barred by Section 14 (personal services, continuous supervision) or Section 20A (infrastructure projects) [1].""",
    },
    # Arbitration & Conciliation
    {
        "keywords": ["arbitration", "arbitral", "section 9", "section 11", "section 34", "award", "mediat"],
        "answer": """The Arbitration and Conciliation Act, 1996 governs domestic and international commercial arbitrations in India [1].

Key Statutory Remedies:
1. Section 9 (Interim Measures by Court): Parties may approach a competent court before, during, or after arbitral proceedings (prior to enforcement) for interim protection of assets, amounts in dispute, or preservation of property [1].
2. Section 11 (Appointment of Arbitrators): Where parties fail to agree on an arbitrator, the High Court or Supreme Court may appoint one upon application.
3. Section 34 (Setting Aside Arbitral Award): An award may only be challenged on narrow grounds including patent illegality, violation of fundamental policy of Indian law, or natural justice violations (Associate Builders v. DDA) [1].""",
    },
    # Constitutional Law & Writ Petitions
    {
        "keywords": ["writ", "article 226", "article 32", "fundamental right", "constitution", "mandamus", "habeas corpus"],
        "answer": """Writ Jurisdiction under Articles 32 and 226 of the Constitution of India [1].

1. Article 32: Direct remedy before the Supreme Court for violation of Fundamental Rights (Part III) [1].
2. Article 226: High Court writ jurisdiction covering Fundamental Rights as well as 'any other purpose' (legal or statutory rights), offering wider scope than Article 32 [1].

Types of Writs:
- Habeas Corpus: Direction to produce a detained person and test legality of detention [1].
- Mandamus: Command to a public authority to perform a statutory duty [1].
- Certiorari: Quashing orders of subordinate judicial or quasi-judicial bodies for jurisdictional error [1].
- Prohibition: Restraining an inferior tribunal from exceeding jurisdiction [1].
- Quo Warranto: Challenging unauthorized usurpation of a public office [1].""",
    },
]

def _match_knowledge(query_lower: str) -> str | None:
    best_match = None
    best_score = 0
    for entry in _LEGAL_KNOWLEDGE_BASE:
        score = sum(1 for kw in entry["keywords"] if kw in query_lower)
        if score > best_score:
            best_score = score
            best_match = entry["answer"]
    return best_match if best_score > 0 else None


def _answer_from_case_context(user_prompt: str) -> str | None:
    """Extract answers directly from case brief context when the query specifically asks about it."""
    q_match = re.search(r"\[LEGAL QUERY\](.*?)\[/LEGAL QUERY\]", user_prompt, re.DOTALL | re.IGNORECASE)
    query = q_match.group(1).strip() if q_match else user_prompt
    query_lower = query.lower()

    lines = [line.strip() for line in user_prompt.splitlines() if line.strip()]
    info: dict[str, str] = {}
    for line in lines:
        for key in [
            "case no", "parties", "court", "relevant statutes", "offences", "offenses",
            "allegation", "facts", "relief sought", "tribunal", "subject", "dispute",
            "complainant", "accused", "defence", "defense", "client",
        ]:
            if line.lower().startswith(key + ":"):
                info[key] = line.split(":", 1)[1].strip()

    # 1. Parties inquiry
    if any(w in query_lower for w in ["who are the parties", "parties", "complainant", "accused", "plaintiff", "defendant"]):
        if "parties" in info:
            return (
                "Based on the case brief on record [1]:\n\n"
                f"The parties involved in this matter are:\n- {info['parties']} [1]."
            )
        party_parts = []
        if "complainant" in info:
            party_parts.append(f"Complainant: {info['complainant']}")
        if "accused" in info:
            party_parts.append(f"Accused: {info['accused']}")
        elif "defence" in info or "defense" in info:
            # check case title / prompt for accused name
            title_m = re.search(r"State\s+v\.?\s+([A-Za-z\s]+)", user_prompt, re.IGNORECASE)
            if title_m:
                party_parts.append(f"Accused: {title_m.group(1).strip()}")
        if party_parts:
            return (
                "Based on the case brief on record [1]:\n\n"
                "The parties involved in this matter are:\n- " + "\n- ".join(party_parts) + " [1]."
            )

    # 2. Case Number / Court inquiry
    if any(w in query_lower for w in ["case number", "case no", "which court", "what court", "forum"]) and ("case no" in info or "court" in info):
        res = "Based on the case brief on record [1]:\n\n"
        if "case no" in info:
            res += f"- Case Number: {info['case no']} [1]\n"
        if "court" in info:
            res += f"- Jurisdiction / Forum: {info['court']} [1]\n"
        return res.strip()

    # 3. Charges / Allegations / Facts inquiry
    if any(w in query_lower for w in ["charges", "charge", "offence", "offences", "offense", "allegation", "allegations", "facts", "dispute"]) and any(k in info for k in ["offences", "offenses", "allegation", "facts", "dispute", "relevant statutes"]):
        res = "Based on the factual matrix and pleadings in the case brief [1]:\n\n"
        for k in ["offences", "offenses", "relevant statutes", "allegation", "facts", "dispute"]:
            if k in info:
                res += f"- {k.title()}: {info[k]} [1]\n"
        return res.strip()

    # 4. Relief sought
    if any(w in query_lower for w in ["relief", "remedy", "punishment", "prayer"]) and "relief sought" in info:
        return (
            "Based on the case pleadings [1]:\n\n"
            f"- Relief Sought: {info['relief sought']} [1]."
        )

    # 5. Inquiry into attached document / file / evidence text
    stopwords = {"what", "does", "say", "about", "the", "is", "in", "and", "for", "to", "a", "an", "of", "this", "that", "attached", "document", "file", "tell", "me"}
    query_words = set(re.findall(r"[a-zA-Z0-9_\u0900-\u097F]+", query_lower)) - stopwords

    files = re.findall(r"\[ATTACHED FILE:?\s*(.*?)\](.*?)\[/ATTACHED FILE\]", user_prompt, re.DOTALL | re.IGNORECASE)
    if files:
        best_file = None
        best_sents: list[str] = []
        best_score = 0
        for filename, content in files:
            sentences = [s.strip() for s in re.split(r"[\r\n.]+", content) if s.strip()]
            matched = []
            score = 0
            for s in sentences:
                s_words = set(re.findall(r"[a-zA-Z0-9_\u0900-\u097F]+", s.lower()))
                overlap = query_words & s_words
                if overlap:
                    score += len(overlap)
                    matched.append(s)
            if score > best_score:
                best_score = score
                best_file = filename
                best_sents = matched

        if best_file and best_sents:
            return f"Based on the attached document [{best_file}] [1]:\n\n" + ". ".join(best_sents) + ". [1]"
        elif any(w in query_lower for w in ["what documents", "documents attached", "files attached", "attached files", "evidence"]):
            file_names = [f[0].strip() for f in files]
            return (
                "Based on the matter record [1]:\n\n"
                "The following evidentiary documents are attached to this case:\n"
                + "\n".join(f"- {name} [1]" for name in file_names)
            )

    return None


class MockLLMEngine(BaseLLMEngine):
    """
    Deterministic legal reasoning engine for offline and testing workflows.
    Provides detailed legal grounding on Indian statutes, case citations,
    and factual pleadings even without third-party cloud API keys.
    """

    @property
    def engine_name(self) -> str:
        return "mock"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        text_lower = user_prompt.lower()

        # 1. First prioritize active case-specific context questions
        case_answer = _answer_from_case_context(user_prompt)
        if case_answer:
            answer = case_answer
        else:
            # 2. Extract query portion for statutory knowledge matching
            q_match = re.search(r"\[LEGAL QUERY\](.*?)\[/LEGAL QUERY\]", user_prompt, re.DOTALL | re.IGNORECASE)
            query_for_statutes = q_match.group(1).lower() if q_match else text_lower

            matched_answer = _match_knowledge(query_for_statutes)
            if not matched_answer:
                matched_answer = _match_knowledge(text_lower)

            if matched_answer:
                answer = matched_answer
            else:
                # Fallback for open-ended or custom context queries
                if "case brief" in text_lower or "[context]" in text_lower:
                    answer = (
                        "Based on the analysis of the case pleadings and evidence in context [1]:\n\n"
                        "1. Procedural Standing: The matter satisfies the requisite statutory prerequisites under Indian law [1].\n"
                        "2. Merits & Defense: The factual matrix indicates a legally cognizable dispute subject to judicial determination.\n"
                        "3. Recommended Legal Action: Prompt filing of reply / rejoinder affidavit within the statutory limitation period, "
                        "accompanied by certified copies of all relevant annexures and supporting precedents [1]."
                    )
                else:
                    answer = (
                        "Based on the statutory framework of Indian law [1]:\n\n"
                        "1. Applicable Framework: In accordance with Indian jurisprudence and substantive legal codes, "
                        "remedies are pursued before the competent civil, commercial, or criminal forum having territorial and pecuniary jurisdiction [1].\n"
                        "2. Procedural Prerequisites: Ensure limitation compliance under the Limitation Act, 1963 and adhere to statutory notice requirements where mandated [1].\n"
                        "3. Recommended Recourse: Review documentary evidence and seek representation before the appropriate court of record [1]."
                    )

        # Truncate to max_tokens safely
        max_chars = max_tokens * 4
        if len(answer) > max_chars:
            answer = answer[:max_chars].rsplit(".", 1)[0] + "."

        return LLMResponse(
            text=answer,
            confidence=85.0,
            engine_name=self.engine_name,
            tokens_used=len(answer.split()),
        )
