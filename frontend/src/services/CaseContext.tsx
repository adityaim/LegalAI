import { createContext, useContext, useState, useEffect } from 'react';
import type { LegalCase, CaseFile, CaseHearing } from '../types';

interface CaseContextType {
  cases: LegalCase[];
  activeCase: LegalCase | null;
  setActiveCaseId: (id: string | null) => void;
  createCase: (newCase: Omit<LegalCase, 'id' | 'createdDate' | 'files' | 'hearings'>) => LegalCase;
  updateCase: (id: string, updates: Partial<LegalCase>) => void;
  deleteCase: (id: string) => void;
  addFileToCase: (caseId: string, file: CaseFile) => void;
  removeFileFromCase: (caseId: string, fileId: string) => void;
  addHearingToCase: (caseId: string, hearing: CaseHearing) => void;
  removeHearingFromCase: (caseId: string, hearingId: string) => void;
}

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

const CaseContext = createContext<CaseContextType | undefined>(undefined);

export function CaseProvider({ children }: { children: React.ReactNode }) {
  const [cases, setCases] = useState<LegalCase[]>(() => {
    const saved = localStorage.getItem('legalai_cases_v2');
    if (saved) {
      try {
        return JSON.parse(saved);
      } catch {
        // fallback
      }
    }
    return DEFAULT_CASES;
  });

  const [activeCaseId, setActiveCaseId] = useState<string | null>(cases[0]?.id || null);

  useEffect(() => {
    localStorage.setItem('legalai_cases_v2', JSON.stringify(cases));
  }, [cases]);

  const activeCase = cases.find((c) => c.id === activeCaseId) || null;

  const createCase = (newCaseData: Omit<LegalCase, 'id' | 'createdDate' | 'files' | 'hearings'>): LegalCase => {
    const newCase: LegalCase = {
      ...newCaseData,
      id: `case-${Date.now()}`,
      createdDate: new Date().toISOString().split('T')[0],
      files: [],
      hearings: [],
    };
    setCases((prev) => [newCase, ...prev]);
    setActiveCaseId(newCase.id);
    return newCase;
  };

  const updateCase = (id: string, updates: Partial<LegalCase>) => {
    setCases((prev) =>
      prev.map((c) => (c.id === id ? { ...c, ...updates } : c))
    );
  };

  const deleteCase = (id: string) => {
    setCases((prev) => prev.filter((c) => c.id !== id));
    if (activeCaseId === id) {
      setActiveCaseId(cases.find((c) => c.id !== id)?.id || null);
    }
  };

  const addFileToCase = (caseId: string, file: CaseFile) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        const updatedFiles = [file, ...c.files];
        const newContextText = `${c.contextText}\n\n[ATTACHED FILE: ${file.name}]\n${file.extractedText || ''}\n[/ATTACHED FILE]`;
        return {
          ...c,
          files: updatedFiles,
          contextText: newContextText,
        };
      })
    );
  };

  const removeFileFromCase = (caseId: string, fileId: string) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        return { ...c, files: c.files.filter((f) => f.id !== fileId) };
      })
    );
  };

  const addHearingToCase = (caseId: string, hearing: CaseHearing) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        const updatedHearings = [hearing, ...c.hearings];
        const newContextText = `${c.contextText}\n\n[COURT HEARING TRANSCRIPT: ${hearing.title} (${hearing.date})]\n${hearing.transcript}\n[/COURT HEARING TRANSCRIPT]`;
        return {
          ...c,
          hearings: updatedHearings,
          contextText: newContextText,
        };
      })
    );
  };

  const removeHearingFromCase = (caseId: string, hearingId: string) => {
    setCases((prev) =>
      prev.map((c) => {
        if (c.id !== caseId) return c;
        return { ...c, hearings: c.hearings.filter((h) => h.id !== hearingId) };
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
        removeFileFromCase,
        addHearingToCase,
        removeHearingFromCase,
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
