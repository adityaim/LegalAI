import { createContext, useContext, useState, useEffect } from 'react';
import type { LegalCase, CaseFile, CaseHearing, GeneralDocument } from '../types';

interface CaseContextType {
  cases: LegalCase[];
  activeCase: LegalCase | null;
  setActiveCaseId: (id: string | null) => void;
  createCase: (
    newCase: Omit<LegalCase, 'id' | 'createdDate' | 'files' | 'hearings'> & {
      files?: CaseFile[];
      hearings?: CaseHearing[];
    }
  ) => LegalCase;
  updateCase: (id: string, updates: Partial<LegalCase>) => void;
  deleteCase: (id: string) => void;
  addFileToCase: (caseId: string, file: CaseFile) => void;
  updateCaseFile: (caseId: string, fileId: string, updates: Partial<CaseFile>) => void;
  removeFileFromCase: (caseId: string, fileId: string) => void;
  addHearingToCase: (caseId: string, hearing: CaseHearing) => void;
  removeHearingFromCase: (caseId: string, hearingId: string) => void;

  // General Legal Documents Library
  generalDocs: GeneralDocument[];
  addGeneralDoc: (doc: Omit<GeneralDocument, 'id' | 'lastUpdated'>) => GeneralDocument;
  updateGeneralDoc: (id: string, updates: Partial<GeneralDocument>) => void;
  deleteGeneralDoc: (id: string) => void;
}

export const DEFAULT_GENERAL_DOCS: GeneralDocument[] = [
  {
    id: 'gdoc-1',
    title: 'Negotiable Instruments Act, 1881 — Section 138 to 142',
    category: 'Statute / Bare Act',
    actYear: '1881',
    jurisdiction: 'India (Central)',
    summary: 'Criminal liability for dishonour of cheques for insufficiency of funds, notice periods, and statutory presumptions.',
    fullText: `NEGOTIABLE INSTRUMENTS ACT, 1881
Chapter XVII: Of Penalties in Case of Dishonour of Certain Cheques for Insufficiency of Funds in the Accounts

Section 138: Dishonour of cheque for insufficiency, etc., of funds in the account.
Where any cheque drawn by a person on an account maintained by him with a banker for payment of any amount of money to another person from out of that account for the discharge, in whole or in part, of any debt or other liability, is returned by the bank unpaid, either because of the amount of money standing to the credit of that account is insufficient to honour the cheque or that it exceeds the amount arranged to be paid from that account by an agreement made with that bank, such person shall be deemed to have committed an offence and shall, without prejudice to any other provisions of this Act, be punished with imprisonment for a term which may be extended to two years, or with fine which may extend to twice the amount of the cheque, or with both:
Provided that nothing contained in this section shall apply unless—
(a) the cheque has been presented to the bank within a period of three months from the date on which it is drawn or within the period of its validity, whichever is earlier;
(b) the payee or the holder in due course of the cheque, as the case may be, makes a demand for the payment of the said amount of money by giving a notice in writing, to the drawer of the cheque, within thirty days of the receipt of information by him from the bank regarding the return of the cheque as unpaid; and
(c) the drawer of such cheque fails to make the payment of the said amount of money to the payee or, as the case may be, to the holder in due course of the cheque, within fifteen days of the receipt of the said notice.

Section 139: Presumption in favour of holder.
It shall be presumed, unless the contrary is proved, that the holder of a cheque received the cheque of the nature referred to in section 138 for the discharge, in whole or in part, of any debt or other liability.

Section 141: Offences by companies.
If the person committing an offence under section 138 is a company, every person who, at the time the offence was committed, was in charge of, and was responsible to, the company for the conduct of the business of the company, as well as the company, shall be deemed to be guilty of the offence and shall be liable to be proceeded against and punished accordingly.`,
    citations: ['Section 138 NI Act', 'Section 139 NI Act', 'Section 141 NI Act'],
    lastUpdated: '2025-01-15',
  },
  {
    id: 'gdoc-2',
    title: 'Indian Penal Code, 1860 — Section 420 & 406 (Cheating & Criminal Breach of Trust)',
    category: 'Statute / Bare Act',
    actYear: '1860',
    jurisdiction: 'India (Central)',
    summary: 'Provisions governing fraudulent inducement, deceit at inception, and misappropriation of entrusted property.',
    fullText: `INDIAN PENAL CODE, 1860

Section 415: Cheating.
Whoever, by deceiving any person, fraudulently or dishonestly induces the person so deceived to deliver any property to any person, or to consent that any person shall retain any property, or intentionally induces the person so deceived to do or omit to do anything which he would not do or omit if he were not so deceived, and which act or omission causes or is likely to cause damage or harm to that person in body, mind, reputation or property, is said to "cheat".

Section 420: Cheating and dishonestly inducing delivery of property.
Whoever cheats and thereby dishonestly induces the person deceived to deliver any property to any person, or to make, alter or destroy the whole or any part of a valuable security, or anything which is signed or sealed, and which is capable of being converted into a valuable security, shall be punished with imprisonment of either description for a term which may extend to seven years, and shall also be liable to fine.

Section 405: Criminal breach of trust.
Whoever, being in any manner entrusted with property, or with any dominion over property, dishonestly misappropriates or converts to his own use that property, or dishonestly uses or disposes of that property in violation of any direction of law prescribing the mode in which such trust is to be discharged, commits "criminal breach of trust".

Section 406: Punishment for criminal breach of trust.
Whoever commits criminal breach of trust shall be punished with imprisonment of either description for a term which may extend to three years, or with fine, or with both.`,
    citations: ['Section 420 IPC', 'Section 415 IPC', 'Section 406 IPC', 'Section 405 IPC'],
    lastUpdated: '2024-11-20',
  },
  {
    id: 'gdoc-3',
    title: 'Code of Criminal Procedure, 1973 — Section 438 (Anticipatory Bail)',
    category: 'Code / Procedure',
    actYear: '1973',
    jurisdiction: 'India (Criminal Procedure)',
    summary: 'Direction for grant of bail to person apprehending arrest under non-bailable accusation.',
    fullText: `CODE OF CRIMINAL PROCEDURE, 1973

Section 438: Direction for grant of bail to person apprehending arrest.
(1) Where any person has reason to believe that he may be arrested on accusation of having committed a non-bailable offence, he may apply to the High Court or the Court of Session for a direction under this section that in the event of such arrest he shall be released on bail; and that Court may, after taking into consideration, inter alia, the following factors, namely:—
(i) the nature and gravity of the accusation;
(ii) the antecedents of the applicant including the fact as to whether he has previously undergone imprisonment on conviction by a Court in respect of any cognizable offence;
(iii) the possibility of the applicant to flee from justice; and
(iv) where the accusation has been made with the object of injuring or humiliating the applicant by having him so arrested, either reject the application forthwith or issue an interim order for the grant of anticipatory bail.

Governing Precedents:
- Sushila Aggarwal v. State (NCT of Delhi) (2020) 5 SCC 1: Anticipatory bail is not inherently limited by time and can continue till trial conclusion.
- Arnesh Kumar v. State of Bihar (2014) 8 SCC 273: Mandatory notice under Section 41A CrPC before arrest in offences punishable up to 7 years.`,
    citations: ['Section 438 CrPC', 'Section 41A CrPC', 'SC: Sushila Aggarwal (2020)', 'SC: Arnesh Kumar (2014)'],
    lastUpdated: '2025-01-10',
  },
  {
    id: 'gdoc-4',
    title: 'Arbitration and Conciliation Act, 1996 — Section 9 & 34',
    category: 'Statute / Bare Act',
    actYear: '1996',
    jurisdiction: 'India (Commercial & Arbitration)',
    summary: 'Interim protection by courts and narrow grounds for setting aside arbitral awards.',
    fullText: `ARBITRATION AND CONCILIATION ACT, 1996

Section 9: Interim measures, etc., by Court.
(1) A party may, before or during arbitral proceedings or at any time after the making of the arbitral award but before it is enforced in accordance with section 36, apply to a court—
(i) for the appointment of a guardian for a minor or person of unsound mind; or
(ii) for an interim measure of protection in respect of:
(a) the preservation, interim custody or sale of any goods which are the subject-matter of the arbitration agreement;
(b) securing the amount in dispute in the arbitration;
(c) the detention, preservation or inspection of any property or thing.

Section 34: Application for setting aside arbitral award.
(1) Recourse to a Court against an arbitral award may be made only by an application for setting aside such award in accordance with sub-section (2) and sub-section (3).
(2) An arbitral award may be set aside by the Court only if:
(a) the party making the application furnishes proof that a party was under some incapacity; or
(b) the Court finds that the arbitral award is in conflict with the public policy of India (patent illegality appearing on the face of the award).`,
    citations: ['Arbitration Act Section 9', 'Arbitration Act Section 34', 'SC: Associate Builders v. DDA'],
    lastUpdated: '2025-02-01',
  },
];

const DEFAULT_CASES: LegalCase[] = [
  {
    id: 'case-101',
    title: 'Alpha Corp v. Zenith Logistics',
    caseNumber: 'CC/1042/2025',
    clientName: 'Alpha Technologies Pvt. Ltd.',
    matterType: 'Litigation',
    court: 'High Court of Delhi',
    status: 'Active',
    description: 'Dishonour of cheque amounting to ₹45,00,000 under Section 138 of the Negotiable Instruments Act, 1881.',
    contextText: `[CASE BRIEF: Alpha Corp v. Zenith Logistics]
Case No: CC/1042/2025 | Court: High Court of Delhi
Parties: Alpha Technologies Pvt. Ltd. (Complainant) vs. Zenith Logistics Ltd. (Accused)
Relevant Statutes: Section 138, 141 of Negotiable Instruments Act, 1881.
Facts: Cheque No. 492104 dated 15 Jan 2025 for ₹45,00,000 dishonoured with remarks "Funds Insufficient".
Statutory demand notice served on 22 Jan 2025 via registered speed post. No payment received within 15 days.
Relief Sought: Maximum punishment under Section 138 (imprisonment up to 2 years and fine up to twice cheque amount).`,
    createdDate: '2025-01-18',
    citations: ['Section 138 NI Act', 'Section 141 NI Act', 'SC: Bir Singh v. Mukesh Kumar (2019)'],
    files: [
      {
        id: 'file-1',
        name: 'Statutory_Demand_Notice_Sec138.pdf',
        size: 245000,
        type: 'document',
        uploadedAt: '2025-01-22',
        extractedText: 'Legal Demand Notice served under proviso (b) to Section 138 of Negotiable Instruments Act 1881 to Zenith Logistics Ltd demanding ₹45,00,000 within 15 days.',
      },
      {
        id: 'file-2',
        name: 'Bank_Return_Memo_Insufficient_Funds.png',
        size: 180000,
        type: 'document',
        uploadedAt: '2025-01-20',
        extractedText: 'State Bank of India Cheque Return Memo. Reason Code 01: Funds Insufficient.',
      },
    ],
    hearings: [
      {
        id: 'hearing-1',
        title: 'Preliminary Appearance & Framing of Notice',
        date: '2025-02-10',
        durationSeconds: 142,
        transcript: 'Counsel for Complainant submits that statutory notice was duly delivered. Accused counsel seeks 3 weeks time for filing affidavit in defense.',
        intent: 'narration',
      },
    ],
  },
  {
    id: 'case-102',
    title: 'State of Maharashtra v. Rajesh Verma',
    caseNumber: 'CR/512/2024',
    clientName: 'Rajesh Verma (Accused)',
    matterType: 'Criminal',
    court: 'Sessions Court, Mumbai',
    status: 'Under Review',
    description: 'Charges framed under Sections 420 (Cheating) and 406 (Criminal Breach of Trust) IPC.',
    contextText: `[CASE BRIEF: State v. Rajesh Verma]
Case No: CR/512/2024 | Sessions Court, Mumbai
Offences: Section 420 IPC (Cheating), Section 406 IPC (Criminal Breach of Trust).
Allegation: Fraudulent inducement of ₹1.2 Crore in commercial property lease venture.
Defense: Commercial dispute with no dishonest intention at the inception of the contract.
Anticipatory bail petition listed for next hearing.`,
    createdDate: '2024-11-04',
    citations: ['Section 420 IPC', 'Section 406 IPC', 'CrPC Section 438'],
    files: [],
    hearings: [],
  },
  {
    id: 'case-103',
    title: 'Horizon Developers Master Concession Agreement',
    caseNumber: 'ARB/88/2025',
    clientName: 'Horizon Infra Ltd.',
    matterType: 'Corporate',
    court: 'Arbitral Tribunal, Delhi',
    status: 'Active',
    description: 'EPC Contract dispute regarding force majeure delays and liquidated damages assessment.',
    contextText: `[CASE BRIEF: Horizon Infra Concession Agreement]
Tribunal: Delhi International Arbitration Centre
Subject: Concession Agreement dated 12 March 2022.
Dispute: Claim of ₹18.5 Cr for material cost escalation and disputed levy of 10% Liquidated Damages.
Arbitration Clause 24 invoked. Section 9 Interim measures already granted by Delhi High Court.`,
    createdDate: '2025-02-01',
    citations: ['Arbitration & Conciliation Act 1996 Section 9', 'Indian Contract Act Section 74'],
    files: [],
    hearings: [],
  },
];

const CASES_STORAGE_KEY = 'legalai_cases_v2';
const ACTIVE_CASE_STORAGE_KEY = 'legalai_active_case_id_v1';

const CaseContext = createContext<CaseContextType | undefined>(undefined);

/**
 * Remove legacy auto-embedded [ATTACHED FILE: ...] and [COURT HEARING ...] blocks
 * from contextText so files and hearings remain the single source of truth.
 */
export function stripLegacyContextAttachments(text: string): string {
  if (!text) return '';
  return text
    .replace(/\n*\[CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES\][\s\S]*?\[\/CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES\]/gi, '')
    .replace(/\n*\[HEARING TRANSCRIPTS\][\s\S]*?\[\/HEARING TRANSCRIPTS\]/gi, '')
    .replace(/\n*\[ATTACHED FILE:[\s\S]*?\[\/ATTACHED FILE\]/gi, '')
    .replace(/\n*\[COURT HEARING(?: TRANSCRIPT)?:[\s\S]*?\[\/COURT HEARING(?: TRANSCRIPT)?\]/gi, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/**
 * Build the complete, up-to-date case context string from the case brief,
 * all attached files' extracted text, and all recorded hearing transcripts.
 */
export function buildCaseContextText(legalCase: LegalCase): string {
  const sections: string[] = [];
  const cleanBrief = stripLegacyContextAttachments(legalCase.contextText || '');

  if (cleanBrief) {
    sections.push(cleanBrief);
  } else {
    sections.push(
      `[CASE: ${legalCase.title}]\nDocket: ${legalCase.caseNumber}\nClient: ${legalCase.clientName}\nCourt: ${legalCase.court}\nDescription: ${legalCase.description}`
    );
  }

  if (legalCase.files && legalCase.files.length > 0) {
    const filesBlock = legalCase.files
      .map((f) => {
        const content = f.extractedText?.trim() || `File attached: ${f.name} (${f.type})`;
        return `[ATTACHED FILE: ${f.name}]\nDocument Type: ${f.type}\nContent:\n${content}\n[/ATTACHED FILE]`;
      })
      .join('\n\n');
    sections.push(
      `[CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES]\n${filesBlock}\n[/CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES]`
    );
  }

  if (legalCase.hearings && legalCase.hearings.length > 0) {
    const hearingsBlock = legalCase.hearings
      .map(
        (h) =>
          `[COURT HEARING: ${h.title} (${h.date})]\nDuration: ${h.durationSeconds}s\nTranscript:\n${h.transcript?.trim() || 'No speech captured during hearing.'}\n[/COURT HEARING]`
      )
      .join('\n\n');
    sections.push(`[HEARING TRANSCRIPTS]\n${hearingsBlock}\n[/HEARING TRANSCRIPTS]`);
  }

  return sections.join('\n\n');
}

export function CaseProvider({ children }: { children: React.ReactNode }) {
  const [cases, setCases] = useState<LegalCase[]>(() => {
    const saved = localStorage.getItem(CASES_STORAGE_KEY);
    if (saved) {
      try {
        const parsed = JSON.parse(saved) as LegalCase[];
        if (Array.isArray(parsed)) {
          return parsed.map((c) => ({
            ...c,
            citations: Array.isArray(c.citations) ? c.citations : [],
            files: Array.isArray(c.files) ? c.files : [],
            hearings: Array.isArray(c.hearings) ? c.hearings : [],
            contextText: stripLegacyContextAttachments(c.contextText || ''),
          }));
        }
      } catch {
        // fallback
      }
    }
    return DEFAULT_CASES;
  });

  const [activeCaseId, setActiveCaseId] = useState<string | null>(() => {
    const saved = localStorage.getItem(ACTIVE_CASE_STORAGE_KEY);
    if (saved === null) {
      return cases[0]?.id || null;
    }
    if (saved === '') {
      return null;
    }
    return cases.some((c) => c.id === saved) ? saved : cases[0]?.id || null;
  });

  useEffect(() => {
    try {
      localStorage.setItem(CASES_STORAGE_KEY, JSON.stringify(cases));
    } catch {
      // Ignore storage quota errors so in-memory state stays usable
    }
  }, [cases]);

  useEffect(() => {
    try {
      localStorage.setItem(ACTIVE_CASE_STORAGE_KEY, activeCaseId ?? '');
    } catch {
      // Ignore storage quota errors
    }
  }, [activeCaseId]);

  const activeCase = cases.find((c) => c.id === activeCaseId) || null;

  const createCase = (
    newCaseData: Omit<LegalCase, 'id' | 'createdDate' | 'files' | 'hearings'> & {
      files?: CaseFile[];
      hearings?: CaseHearing[];
    }
  ): LegalCase => {
    const newCase: LegalCase = {
      ...newCaseData,
      contextText: stripLegacyContextAttachments(newCaseData.contextText || ''),
      id: `case-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      createdDate: new Date().toISOString().split('T')[0],
      citations: Array.isArray(newCaseData.citations) ? newCaseData.citations : [],
      files: Array.isArray(newCaseData.files) ? newCaseData.files : [],
      hearings: Array.isArray(newCaseData.hearings) ? newCaseData.hearings : [],
    };
    setCases((prev) => [newCase, ...prev]);
    setActiveCaseId(newCase.id);
    return newCase;
  };

  const updateCase = (id: string, updates: Partial<LegalCase>) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== id) return c;
        const nextUpdates: Partial<LegalCase> = { ...updates };
        if (typeof nextUpdates.contextText === 'string') {
          nextUpdates.contextText = stripLegacyContextAttachments(nextUpdates.contextText);
        }
        return {
          ...c,
          ...nextUpdates,
          files: Array.isArray(nextUpdates.files) ? nextUpdates.files : c.files || [],
          hearings: Array.isArray(nextUpdates.hearings) ? nextUpdates.hearings : c.hearings || [],
        };
      })
    );
  };

  const deleteCase = (id: string) => {
    const remaining = cases.filter((c) => c.id !== id);
    setCases(remaining);
    if (activeCaseId === id) {
      setActiveCaseId(remaining[0]?.id || null);
    }
  };

  const addFileToCase = (caseId: string, file: CaseFile) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        const existingFiles = Array.isArray(c.files) ? c.files : [];
        const updatedFiles = [file, ...existingFiles.filter((f) => f.id !== file.id)];
        return {
          ...c,
          contextText: stripLegacyContextAttachments(c.contextText || ''),
          files: updatedFiles,
        };
      })
    );
  };

  const removeFileFromCase = (caseId: string, fileId: string) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        return {
          ...c,
          contextText: stripLegacyContextAttachments(c.contextText || ''),
          files: (c.files || []).filter((f) => f.id !== fileId),
        };
      })
    );
  };

  const addHearingToCase = (caseId: string, hearing: CaseHearing) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        const existingHearings = Array.isArray(c.hearings) ? c.hearings : [];
        const updatedHearings = [hearing, ...existingHearings.filter((h) => h.id !== hearing.id)];
        return {
          ...c,
          contextText: stripLegacyContextAttachments(c.contextText || ''),
          hearings: updatedHearings,
        };
      })
    );
  };

  const removeHearingFromCase = (caseId: string, hearingId: string) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        return {
          ...c,
          contextText: stripLegacyContextAttachments(c.contextText || ''),
          hearings: (c.hearings || []).filter((h) => h.id !== hearingId),
        };
      })
    );
  };

  const [generalDocs, setGeneralDocs] = useState<GeneralDocument[]>(() => {
    const saved = localStorage.getItem('legalai_general_docs_v1');
    if (saved) {
      try {
        return JSON.parse(saved);
      } catch {
        // fallback
      }
    }
    return DEFAULT_GENERAL_DOCS;
  });

  useEffect(() => {
    localStorage.setItem('legalai_general_docs_v1', JSON.stringify(generalDocs));
  }, [generalDocs]);

  const addGeneralDoc = (docData: Omit<GeneralDocument, 'id' | 'lastUpdated'>): GeneralDocument => {
    const newDoc: GeneralDocument = {
      ...docData,
      id: `gdoc-${Date.now()}`,
      lastUpdated: new Date().toISOString().split('T')[0],
    };
    setGeneralDocs((prev) => [newDoc, ...prev]);
    return newDoc;
  };

  const updateGeneralDoc = (id: string, updates: Partial<GeneralDocument>) => {
    setGeneralDocs((prev) =>
      prev.map((d) => (d.id === id ? { ...d, ...updates, lastUpdated: new Date().toISOString().split('T')[0] } : d))
    );
  };

  const deleteGeneralDoc = (id: string) => {
    setGeneralDocs((prev) => prev.filter((d) => d.id !== id));
  };

  const updateCaseFile = (caseId: string, fileId: string, updates: Partial<CaseFile>) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        const updatedFiles = (c.files || []).map((f) => (f.id === fileId ? { ...f, ...updates } : f));
        return {
          ...c,
          contextText: stripLegacyContextAttachments(c.contextText || ''),
          files: updatedFiles,
        };
      })
    );
  };

  return (
    <CaseContext.Provider
      value={{
        cases,
        activeCase,
        setActiveCaseId,
        createCase,
        updateCase,
        deleteCase,
        addFileToCase,
        updateCaseFile,
        removeFileFromCase,
        addHearingToCase,
        removeHearingFromCase,
        generalDocs,
        addGeneralDoc,
        updateGeneralDoc,
        deleteGeneralDoc,
      }}
    >
      {children}
    </CaseContext.Provider>
  );
}

export function useCase() {
  const ctx = useContext(CaseContext);
  if (!ctx) {
    throw new Error('useCase must be used within a CaseProvider');
  }
  return ctx;
}
