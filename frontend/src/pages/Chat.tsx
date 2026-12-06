import { useState, useRef, useEffect, useMemo } from 'react';
import ReactMarkdown from 'react-markdown';
import ResultDisplay from '../components/ResultDisplay';
import AudioRecorder from '../components/AudioRecorder';
import { useCase, buildCaseContextText, stripLegacyContextAttachments } from '../services/CaseContext';
import {
  API_BASE,
  fuseModalities,
  ragIngest,
  ragQuery,
  llmReason,
  formatResponse,
} from '../services/api';
import type { LegalAnswer, FormattedResponse, Citation, LegalCase } from '../types';
import {
  Send,
  Bot,
  User,
  Trash2,
  Loader2,
  Scale,
  Briefcase,
  Info,
  Radio,
  FileText,
  ChevronDown,
  ChevronUp,
  X,
  ExternalLink,
  BookOpen,
  Mic,
  Eye,
  EyeOff,
} from 'lucide-react';

interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  answer?: LegalAnswer;
  formatted?: FormattedResponse;
  timestamp: Date;
  processingTime?: number;
  caseTag?: string;
  language?: string;
}

const DEFAULT_WELCOME_MESSAGE: Message = {
  id: 'welcome',
  role: 'system',
  content:
    '### ⚖️ Legal AI Assistant\n' +
    'Grounded multi-tier legal reasoning powered by **Fusion + RAG + LLM Reasoning** with statutory citation verification.\n\n' +
    '**Interactive Features Active:**\n' +
    '- **Isolated Matter Chats**: Chat history is persisted and scoped individually per case.\n' +
    '- **Interactive Citations Drawer**: When an answer generates citations, an interactive panel opens on the right highlighting the exact cited source excerpts with one-click jump-to-citation controls.\n' +
    '- **Live Voice Dictation**: Instant audio speech-to-text without waiting for pause or silence.',
  timestamp: new Date(),
};

function buildWelcomeContent(activeCase: LegalCase | null): string {
  if (!activeCase) return DEFAULT_WELCOME_MESSAGE.content;

  const cleanBrief =
    stripLegacyContextAttachments(activeCase.contextText || '').trim() ||
    activeCase.description;
  const briefPreview =
    cleanBrief.length > 280 ? `${cleanBrief.slice(0, 280).trimEnd()}…` : cleanBrief;

  const filesSummary =
    activeCase.files.length > 0
      ? `\n- **Attached Documents / Media (${activeCase.files.length}):** ` +
        activeCase.files
          .map((f) => {
            const chars = f.extractedText?.trim().length || 0;
            return chars > 0
              ? `\`${f.name}\` (${f.type}, ${chars} chars extracted)`
              : `\`${f.name}\` (${f.type}, no text extracted)`;
          })
          .join(', ')
      : '';

  const hearingsSummary =
    activeCase.hearings.length > 0
      ? `\n- **Court Hearing Transcripts (${activeCase.hearings.length}):** ` +
        activeCase.hearings
          .map((h) => {
            const chars = h.transcript?.trim().length || 0;
            return chars > 0
              ? `\`${h.title}\` (${h.date}, ${chars} chars)`
              : `\`${h.title}\` (${h.date}, empty transcript)`;
          })
          .join(', ')
      : '';

  const briefLine = briefPreview ? `\n- **Case Brief:** ${briefPreview}` : '';

  return (
    `### ⚖️ Matter Consultation: ${activeCase.title}\n` +
    `**Case Number:** \`${activeCase.caseNumber}\` | **Court:** ${activeCase.court}` +
    `${briefLine}${filesSummary}${hearingsSummary}\n\n` +
    `Ask any question regarding the case facts, uploaded documents, hearing transcripts, or statutory provisions under Indian Law.`
  );
}

function buildCaseFusionPayload(activeCase: LegalCase, language: 'en' | 'hi') {
  const cleanBrief = stripLegacyContextAttachments(activeCase.contextText || '');
  const briefText =
    cleanBrief ||
    `[CASE: ${activeCase.title}]\nDocket: ${activeCase.caseNumber}\nClient: ${activeCase.clientName}\nCourt: ${activeCase.court}\nDescription: ${activeCase.description}`;

  const fusionPayload: {
    ocr_result?: Record<string, unknown>;
    asr_result?: Record<string, unknown>;
    typed_text: string;
  } = {
    typed_text: briefText,
  };

  const docFiles = (activeCase.files || []).filter((f) => f.type !== 'audio');
  if (docFiles.length > 0) {
    const filesBlock = docFiles
      .map((f) => {
        const content = f.extractedText?.trim() || `File attached: ${f.name} (${f.type})`;
        return `[ATTACHED FILE: ${f.name}]\nDocument Type: ${f.type}\nContent:\n${content}\n[/ATTACHED FILE]`;
      })
      .join('\n\n');
    const ocrFullText = `[CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES]\n${filesBlock}\n[/CASE EVIDENTIARY DOCUMENTS & UPLOADED FILES]`;

    fusionPayload.ocr_result = {
      source: 'OCR',
      language,
      pages: Math.max(1, docFiles.length),
      full_text: ocrFullText,
      blocks: [],
      metadata: {
        doc_type: activeCase.matterType,
        parties: activeCase.clientName ? [activeCase.clientName] : [],
        date: activeCase.createdDate,
        jurisdiction: activeCase.court,
      },
      processing_time_s: 0.01,
      low_confidence_pages: [],
    };
  }

  const audioFiles = (activeCase.files || []).filter((f) => f.type === 'audio');
  const hearings = activeCase.hearings || [];
  const audioEntries: Array<{ text: string; duration: number }> = [];

  for (const f of audioFiles) {
    const content = f.extractedText?.trim() || `Audio recording attached: ${f.name}`;
    audioEntries.push({
      text: `[ATTACHED FILE: ${f.name}]\nDocument Type: audio\nContent:\n${content}\n[/ATTACHED FILE]`,
      duration: 1,
    });
  }

  for (const h of hearings) {
    const transcript = h.transcript?.trim() || '(No transcript recorded)';
    audioEntries.push({
      text: `[COURT HEARING: ${h.title} (${h.date})]\nDuration: ${h.durationSeconds}s\nTranscript:\n${transcript}\n[/COURT HEARING]`,
      duration: Math.max(1, h.durationSeconds || 1),
    });
  }

  if (audioEntries.length > 0) {
    const asrTranscriptText = `[HEARING TRANSCRIPTS]\n${audioEntries.map((e) => e.text).join('\n\n')}\n[/HEARING TRANSCRIPTS]`;
    let cursorS = 0;
    const segments = audioEntries.map((entry, idx) => {
      const start_s = cursorS;
      const end_s = start_s + entry.duration;
      cursorS = end_s;
      const prefix = idx === 0 ? '[HEARING TRANSCRIPTS]\n' : '';
      const suffix = idx === audioEntries.length - 1 ? '\n[/HEARING TRANSCRIPTS]' : '';
      return {
        segment_id: idx,
        start_s,
        end_s,
        text: `${prefix}${entry.text}${suffix}`,
        confidence: 95.0,
        no_speech_prob: 0.0,
        review_required: false,
        asr_engine: 'whisper',
        language,
      };
    });

    fusionPayload.asr_result = {
      source: 'ASR',
      language,
      language_probability: 1.0,
      duration_s: Math.max(1, cursorS),
      transcript: asrTranscriptText,
      segments,
      intent: 'unknown',
      processing_time_s: 0.01,
      low_confidence_segments: 0,
    };
  }

  return fusionPayload;
}

export default function Chat() {
  const { cases, activeCase, setActiveCaseId } = useCase();

  // Language state (Feature: English ↔ Hindi)
  const [selectedLanguage, setSelectedLanguage] = useState<'en' | 'hi'>('en');

  // Case-isolated message history map: caseId (or 'general') -> Message[]
  const [caseChatMap, setCaseChatMap] = useState<Record<string, Message[]>>(() => {
    const saved = localStorage.getItem('legalai_case_chats_v1');
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        // Revive timestamps to Date objects
        const revived: Record<string, Message[]> = {};
        for (const [k, v] of Object.entries(parsed)) {
          revived[k] = (v as Message[]).map((m) => ({ ...m, timestamp: new Date(m.timestamp) }));
        }
        return revived;
      } catch {
        // fallback
      }
    }
    return {
      general: [DEFAULT_WELCOME_MESSAGE],
    };
  });

  const activeKey = activeCase ? activeCase.id : 'general';
  const caseContextText = useMemo(
    () => (activeCase ? buildCaseContextText(activeCase) : ''),
    [activeCase]
  );
  const welcomeContent = useMemo(() => buildWelcomeContent(activeCase), [activeCase]);

  // Keep welcome dispatch synchronized with the active case's current brief, files, and hearings
  const messages = useMemo(() => {
    const stored = caseChatMap[activeKey];
    if (!stored || stored.length === 0) {
      return [{ ...DEFAULT_WELCOME_MESSAGE, content: welcomeContent }];
    }
    return stored.map((m) => (m.id === 'welcome' ? { ...m, content: welcomeContent } : m));
  }, [caseChatMap, activeKey, welcomeContent]);

  // Save to localStorage whenever caseChatMap updates
  useEffect(() => {
    localStorage.setItem('legalai_case_chats_v1', JSON.stringify(caseChatMap));
  }, [caseChatMap]);

  const [input, setInput] = useState('');
  const [liveVoicePreview, setLiveVoicePreview] = useState<string>('');
  const [isLoading, setIsLoading] = useState(false);

  // ─── Right Panel: Interactive Citations & Document Inspector ─────────────────
  const [citationDrawerOpen, setCitationDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<'context' | 'citations'>('context');
  const [activeCitations, setActiveCitations] = useState<Citation[]>([]);
  const [activeDocContext, setActiveDocContext] = useState<string>('');
  const [highlightedIndex, setHighlightedIndex] = useState<number>(0);
  const [showInlinePreview, setShowInlinePreview] = useState(false);
  const [selectedContextItemId, setSelectedContextItemId] = useState<string | null>(null);
  const citationRefs = useRef<(HTMLDivElement | null)[]>([]);
  const contextItemRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // Reset stale citations and drawer selection when switching cases
  useEffect(() => {
    setActiveCitations([]);
    setHighlightedIndex(0);
    citationRefs.current = [];
    setSelectedContextItemId(null);
    setShowInlinePreview(false);
    if (!activeCase) {
      setCitationDrawerOpen(false);
    } else if (drawerTab === 'citations') {
      setDrawerTab('context');
    }
  }, [activeCase?.id]);

  // Auto-update inspector context whenever activeCase brief, files, or hearings change
  useEffect(() => {
    setActiveDocContext(caseContextText);
  }, [caseContextText]);

  // Scroll to selected file/hearing inside Case Context drawer when clicked from banner chip
  useEffect(() => {
    if (citationDrawerOpen && drawerTab === 'context' && selectedContextItemId) {
      contextItemRefs.current[selectedContextItemId]?.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
      });
    }
  }, [citationDrawerOpen, drawerTab, selectedContextItemId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Jump to specific citation item in the drawer
  const scrollToCitation = (idx: number) => {
    setHighlightedIndex(idx);
    const targetEl = citationRefs.current[idx];
    if (targetEl) {
      targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  const setMessagesForCurrentCase = (updater: (prev: Message[]) => Message[]) => {
    setCaseChatMap((prevMap) => {
      const currentList = prevMap[activeKey] || [
        { ...DEFAULT_WELCOME_MESSAGE, content: welcomeContent },
      ];
      const updatedList = updater(currentList);
      return {
        ...prevMap,
        [activeKey]: updatedList,
      };
    });
  };

  const openContextDrawerForItem = (itemId?: string) => {
    if (itemId) {
      setSelectedContextItemId(itemId);
    }
    setDrawerTab('context');
    setCitationDrawerOpen(true);
  };

  const sendMessageWithQuery = async (queryText: string) => {
    const query = queryText.trim();
    if (!query || isLoading) return;

    const userMsg: Message = {
      id: Date.now().toString(),
      role: 'user',
      content: query,
      timestamp: new Date(),
      caseTag: activeCase ? activeCase.caseNumber : undefined,
      language: selectedLanguage,
    };

    setMessagesForCurrentCase((prev) => [...prev, userMsg]);
    setInput('');
    setLiveVoicePreview('');
    setIsLoading(true);

    try {
      const startTime = performance.now();

      // 1. Prepare multimodal context (Case brief + ALL attached files + ALL hearings, without query pollution)
      const fusionPayload = activeCase
        ? buildCaseFusionPayload(activeCase, selectedLanguage)
        : { typed_text: query };

      // 2. Fuse (OCR documents + ASR hearing transcripts + typed brief)
      const fused = await fuseModalities(fusionPayload);

      // Determine RAG collection: isolate by activeCase id to prevent cross-matter leakage
      const caseCollection = activeCase
        ? `case_${activeCase.id.replace(/[^a-zA-Z0-9_-]/g, '_')}`
        : 'legal_ai_default';

      // 3. Ingest into RAG Vector Store (replace case collection so edited/deleted docs/hearings stay current)
      await ragIngest(
        fused as unknown as Record<string, unknown>,
        caseCollection,
        Boolean(activeCase)
      );

      // 4. Query RAG with sufficient top_k to cover multi-document & multi-hearing case contexts
      const topK = activeCase
        ? Math.min(50, Math.max(12, (activeCase.files.length + activeCase.hearings.length) * 4 + 4))
        : 8;
      const retrieval = await ragQuery(query, topK, caseCollection);

      const retrievalContext =
        retrieval.chunks.length > 0
          ? `[CONTEXT]\n${retrieval.chunks
              .map(
                (c, i) =>
                  `[${i + 1}] source=${c.source_modality} score=${c.score != null ? c.score.toFixed(3) : '0.000'}\n${c.text}`
              )
              .join('\n\n')}\n[/CONTEXT]`
          : '';

      // 5. LLM Reasoning with statutory grounding and target language
      const answer = await llmReason({
        query,
        fused_document_text: fused.fused_text,
        retrieval_context: retrievalContext,
        language: selectedLanguage,
        detected_intent: fused.detected_intent,
        max_tokens: activeCase ? 2048 : 1024,
      });

      // 6. Format response
      const formatted = await formatResponse(
        answer as unknown as Record<string, unknown>,
        'markdown'
      );

      const elapsed = (performance.now() - startTime) / 1000;

      const assistantMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: formatted.answer,
        answer,
        formatted,
        timestamp: new Date(),
        processingTime: elapsed,
        caseTag: activeCase ? activeCase.caseNumber : undefined,
        language: selectedLanguage,
      };

      setMessagesForCurrentCase((prev) => [...prev, assistantMsg]);

      // Automatically open the Citation Drawer on the right if citations were identified
      if (answer.citations && answer.citations.length > 0) {
        setActiveCitations(answer.citations);
        setActiveDocContext(caseContextText);
        setDrawerTab('citations');
        setCitationDrawerOpen(true);
        setHighlightedIndex(0);
      }
    } catch (err: unknown) {
      const errMsg = err instanceof Error ? err.message : 'An error occurred';
      setMessagesForCurrentCase((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'assistant',
          content: `⚠️ **Processing Error**: ${errMsg}\n\nEnsure backend is responding at \`${API_BASE}\`.`,
          timestamp: new Date(),
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessageWithQuery(input);
    }
  };

  const handleLiveInterim = (interim: string) => {
    setLiveVoicePreview(interim);
  };

  const handleVoiceTranscript = (transcript: string) => {
    setLiveVoicePreview('');
    setInput((prev) => {
      const cleaned = prev.trim();
      return cleaned ? `${cleaned} ${transcript}` : transcript;
    });
    inputRef.current?.focus();
  };

  const clearChat = () => {
    setCaseChatMap((prev) => ({
      ...prev,
      [activeKey]: [
        {
          id: 'welcome',
          role: 'system',
          content: welcomeContent,
          timestamp: new Date(),
        },
      ],
    }));
    setCitationDrawerOpen(false);
  };

  const activeDocFiles = activeCase ? activeCase.files.filter((f) => f.type !== 'audio') : [];
  const activeAudioFiles = activeCase ? activeCase.files.filter((f) => f.type === 'audio') : [];
  const extractedDocCount = activeDocFiles.filter((f) => Boolean(f.extractedText?.trim())).length;
  const transcriptCount = activeCase
    ? activeCase.hearings.filter((h) => Boolean(h.transcript?.trim())).length +
      activeAudioFiles.filter((f) => Boolean(f.extractedText?.trim())).length
    : 0;

  return (
    <div
      style={{
        display: 'flex',
        height: 'calc(100vh - 64px)',
        width: '100%',
        overflow: 'hidden',
        position: 'relative',
      }}
    >
      {/* ─── MAIN CHAT COLUMN ────────────────────────────────────────────────── */}
      <div
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          height: '100%',
          maxWidth: citationDrawerOpen ? 'calc(100% - 420px)' : 1100,
          margin: citationDrawerOpen ? '0 16px 0 auto' : '0 auto',
          transition: 'all 0.25s cubic-bezier(0.4, 0, 0.2, 1)',
        }}
      >
        {/* Header & Case Scoping Toolbar */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            paddingBottom: 12,
            borderBottom: '1px solid var(--border)',
            marginBottom: 12,
            flexShrink: 0,
          }}
        >
          <div>
            <h2
              style={{
                fontSize: '1.35rem',
                fontWeight: 800,
                color: 'var(--text-primary)',
                letterSpacing: '-0.02em',
              }}
            >
              Legal Chat Assistant
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginTop: 2 }}>
              {activeCase
                ? `Scoped to Matter: ${activeCase.title} (${activeCase.caseNumber})`
                : 'General multimodal consultation grounded in Indian jurisprudence'}
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            {/* Multilingual Toggle */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 2,
                background: '#ffffff',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '2px 4px',
              }}
            >
              <button
                type="button"
                className={`btn btn-sm ${selectedLanguage === 'en' ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => setSelectedLanguage('en')}
                style={{ padding: '3px 8px', fontSize: '0.72rem' }}
              >
                EN
              </button>
              <button
                type="button"
                className={`btn btn-sm ${selectedLanguage === 'hi' ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => setSelectedLanguage('hi')}
                style={{ padding: '3px 8px', fontSize: '0.72rem' }}
              >
                हिन्दी
              </button>
            </div>

            {/* Matter Selector */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <Briefcase size={15} color="var(--accent)" />
              <select
                className="select"
                value={activeCase?.id || ''}
                onChange={(e) => setActiveCaseId(e.target.value || null)}
                style={{
                  fontSize: '0.8rem',
                  fontWeight: 600,
                  padding: '5px 28px 5px 10px',
                  height: 34,
                  minWidth: 230,
                }}
              >
                <option value="">General Legal Query (No Case)</option>
                {cases.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.caseNumber} - {c.title}
                  </option>
                ))}
              </select>
            </div>

            {/* Toggle Case Context Drawer */}
            {activeCase && (
              <button
                type="button"
                className={`btn btn-sm ${citationDrawerOpen && drawerTab === 'context' ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => {
                  if (citationDrawerOpen && drawerTab === 'context') {
                    setCitationDrawerOpen(false);
                  } else {
                    setDrawerTab('context');
                    setCitationDrawerOpen(true);
                  }
                }}
                style={{ fontSize: '0.74rem', padding: '6px 10px' }}
                title="View Case Brief, Extracted Document Texts & Hearing Transcripts"
              >
                <FileText size={14} />
                <span>
                  Case Context ({activeCase.files.length + activeCase.hearings.length})
                </span>
              </button>
            )}

            {/* Toggle Citation Drawer manually if citations available */}
            {activeCitations.length > 0 && (
              <button
                type="button"
                className={`btn btn-sm ${citationDrawerOpen && drawerTab === 'citations' ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => {
                  if (citationDrawerOpen && drawerTab === 'citations') {
                    setCitationDrawerOpen(false);
                  } else {
                    setDrawerTab('citations');
                    setCitationDrawerOpen(true);
                  }
                }}
                style={{ fontSize: '0.74rem', padding: '6px 10px' }}
                title="Toggle Citations & Documents Inspector"
              >
                <BookOpen size={14} />
                <span>
                  {citationDrawerOpen && drawerTab === 'citations'
                    ? 'Hide Citations'
                    : `Citations (${activeCitations.length})`}
                </span>
              </button>
            )}

            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={clearChat}
              title="Clear current case conversation"
              style={{ fontSize: '0.74rem' }}
            >
              <Trash2 size={13} /> Clear
            </button>
          </div>
        </div>

        {/* Active Matter Brief Banner */}
        {activeCase && (
          <div
            style={{
              background: 'var(--accent-soft)',
              border: '1px solid var(--accent-border)',
              borderRadius: 'var(--radius)',
              padding: '10px 14px',
              marginBottom: 10,
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
              flexShrink: 0,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                <Info size={15} color="var(--accent)" style={{ flexShrink: 0 }} />
                <span style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Matter Scoped: <strong>{activeCase.title}</strong> • Court: {activeCase.court} • Docs:{' '}
                  {activeDocFiles.length} ({extractedDocCount} extracted) • Hearings/Audio:{' '}
                  {activeCase.hearings.length + activeAudioFiles.length} ({transcriptCount} transcripts)
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={() => setShowInlinePreview((prev) => !prev)}
                  style={{ fontSize: '0.7rem', padding: '3px 8px', display: 'inline-flex', alignItems: 'center', gap: 4 }}
                  title="Toggle inline preview of case brief, extracted documents, and hearing transcripts"
                >
                  {showInlinePreview ? <EyeOff size={12} /> : <Eye size={12} />}
                  <span>{showInlinePreview ? 'Hide Preview' : 'Preview Context'}</span>
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={() => openContextDrawerForItem()}
                  style={{ fontSize: '0.7rem', padding: '3px 8px' }}
                >
                  Inspect Extracted Context
                </button>
                <span className="badge badge-accent" style={{ fontSize: '0.68rem' }}>
                  {activeCase.matterType}
                </span>
              </div>
            </div>

            {(activeCase.files.length > 0 || activeCase.hearings.length > 0) && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {activeCase.files.map((file) => {
                  const hasExtracted = Boolean(file.extractedText?.trim());
                  const charCount = file.extractedText?.trim().length || 0;
                  return (
                    <button
                      key={file.id}
                      type="button"
                      onClick={() => openContextDrawerForItem(file.id)}
                      title={
                        hasExtracted
                          ? `${file.extractedText!.slice(0, 180)} (${charCount} chars)`
                          : `${file.name} (no extracted text)`
                      }
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 5,
                        padding: '3px 8px',
                        borderRadius: 999,
                        border:
                          selectedContextItemId === file.id && citationDrawerOpen && drawerTab === 'context'
                            ? '1px solid var(--accent)'
                            : '1px solid var(--border)',
                        background: '#ffffff',
                        color: 'var(--text-secondary)',
                        fontSize: '0.7rem',
                        fontWeight: 600,
                        cursor: 'pointer',
                      }}
                    >
                      {file.type === 'audio' ? (
                        <Mic size={11} color="#9333ea" />
                      ) : (
                        <FileText size={11} color="var(--accent)" />
                      )}
                      <span>{file.name}</span>
                      <span
                        style={{
                          fontSize: '0.62rem',
                          color: hasExtracted ? '#15803d' : '#b45309',
                          fontWeight: 700,
                        }}
                      >
                        {hasExtracted ? `• ${charCount}ch` : '• empty'}
                      </span>
                    </button>
                  );
                })}
                {activeCase.hearings.map((hearing) => {
                  const hasTranscript = Boolean(hearing.transcript?.trim());
                  const charCount = hearing.transcript?.trim().length || 0;
                  return (
                    <button
                      key={hearing.id}
                      type="button"
                      onClick={() => openContextDrawerForItem(hearing.id)}
                      title={
                        hasTranscript
                          ? `${hearing.transcript.slice(0, 180)} (${charCount} chars)`
                          : hearing.title
                      }
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 5,
                        padding: '3px 8px',
                        borderRadius: 999,
                        border:
                          selectedContextItemId === hearing.id && citationDrawerOpen && drawerTab === 'context'
                            ? '1px solid #4f46e5'
                            : '1px solid #c7d2fe',
                        background: '#eef2ff',
                        color: '#3730a3',
                        fontSize: '0.7rem',
                        fontWeight: 600,
                        cursor: 'pointer',
                      }}
                    >
                      <Mic size={11} color="#4f46e5" />
                      <span>
                        {hearing.title} ({hearing.date})
                      </span>
                      <span style={{ fontSize: '0.62rem', opacity: 0.8 }}>
                        {hasTranscript ? `• ${charCount}ch` : '• empty'}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}

            {showInlinePreview && (
              <div
                className="fade-in"
                style={{
                  background: '#ffffff',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '10px 12px',
                  maxHeight: 170,
                  overflowY: 'auto',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: '0.72rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                    Active Case Context Snapshot ({caseContextText.length.toLocaleString()} chars)
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm btn-secondary"
                    onClick={() => openContextDrawerForItem()}
                    style={{ fontSize: '0.66rem', padding: '2px 7px' }}
                  >
                    Open Full Inspector →
                  </button>
                </div>
                <pre
                  style={{
                    fontSize: '0.72rem',
                    lineHeight: 1.5,
                    color: 'var(--text-secondary)',
                    whiteSpace: 'pre-wrap',
                    fontFamily: 'inherit',
                    margin: 0,
                  }}
                >
                  {caseContextText}
                </pre>
              </div>
            )}
          </div>
        )}

        {/* Messages Scroll Area */}
        <div
          style={{
            flex: 1,
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: 14,
            paddingRight: 6,
            paddingBottom: 16,
          }}
        >
          {messages.map((msg) => (
            <ChatBubble
              key={msg.id}
              message={msg}
              onInspectCitations={(citations) => {
                setActiveCitations(citations);
                setActiveDocContext(caseContextText);
                setDrawerTab('citations');
                setCitationDrawerOpen(true);
                setHighlightedIndex(0);
              }}
            />
          ))}

          {isLoading && (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 12,
                padding: '14px 18px',
                background: '#ffffff',
                borderRadius: 'var(--radius)',
                border: '1px solid var(--border)',
                boxShadow: 'var(--shadow-xs)',
                alignSelf: 'flex-start',
              }}
            >
              <Loader2
                size={16}
                color="var(--accent)"
                style={{ animation: 'spin 1s linear infinite' }}
              />
              <span
                className="pulse"
                style={{
                  fontSize: '0.82rem',
                  color: 'var(--text-secondary)',
                  fontWeight: 600,
                }}
              >
                Synthesizing response through Fusion → Vector RAG → Legal Reasoner…
              </span>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Input Tray */}
        <div
          style={{
            flexShrink: 0,
            paddingTop: 8,
            background: 'var(--bg-primary)',
          }}
        >
          {/* Live Speaking Indicator Overlay */}
          {liveVoicePreview && (
            <div
              className="fade-in"
              style={{
                background: '#fef2f2',
                border: '1px solid #fecaca',
                borderRadius: 'var(--radius-sm)',
                padding: '6px 12px',
                marginBottom: 6,
                display: 'flex',
                alignItems: 'center',
                gap: 8,
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                  color: '#dc2626',
                  fontWeight: 700,
                  fontSize: '0.72rem',
                  textTransform: 'uppercase',
                }}
              >
                <Radio size={13} className="spin" style={{ animation: 'spin 2s linear infinite' }} />
                Live Speaking:
              </div>
              <span style={{ fontSize: '0.82rem', color: '#1e293b', fontStyle: 'italic', fontWeight: 500 }}>
                "{liveVoicePreview}"
              </span>
            </div>
          )}

          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
              background: '#ffffff',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius)',
              padding: 10,
              boxShadow: 'var(--shadow-sm)',
            }}
          >
            <textarea
              ref={inputRef}
              className="input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                activeCase
                  ? `Ask question on ${activeCase.caseNumber} (${activeCase.clientName})...`
                  : 'Enter your legal question, paste document text, or record via microphone...'
              }
              style={{
                border: 'none',
                background: 'transparent',
                resize: 'none',
                padding: '4px 6px',
                fontSize: '0.88rem',
                minHeight: 52,
                outline: 'none',
                boxShadow: 'none',
              }}
              rows={2}
            />

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <AudioRecorder
                  onTranscriptReady={handleVoiceTranscript}
                  onLiveInterimText={handleLiveInterim}
                  disabled={isLoading}
                />
                <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  {liveVoicePreview
                    ? 'Listening live…'
                    : selectedLanguage === 'hi'
                    ? 'हिन्दी वाक्-पहचान तैयार'
                    : 'Voice ASR Ready'}
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  Press <kbd style={{ padding: '2px 4px', background: '#f1f5f9', borderRadius: 4 }}>Enter</kbd>
                </span>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => sendMessageWithQuery(input)}
                  disabled={!input.trim() || isLoading}
                  style={{ padding: '8px 18px', display: 'flex', alignItems: 'center', gap: 6 }}
                >
                  <Send size={15} />
                  <span>Consult</span>
                </button>
              </div>
            </div>
          </div>

          <p
            style={{
              fontSize: '0.7rem',
              color: 'var(--text-muted)',
              marginTop: 6,
              textAlign: 'center',
            }}
          >
            Legal AI provides decision-support analysis with statutory citations. Always verify opinions before judicial filings.
          </p>
        </div>
      </div>

      {/* ─── RIGHT PANEL: CASE CONTEXT & CITATIONS INSPECTOR ───────────────── */}
      {citationDrawerOpen && (
        <aside
          className="fade-in"
          style={{
            width: 420,
            height: '100%',
            background: '#ffffff',
            borderLeft: '1px solid var(--border)',
            display: 'flex',
            flexDirection: 'column',
            boxShadow: 'var(--shadow-md)',
            zIndex: 40,
            flexShrink: 0,
          }}
        >
          {/* Drawer Header */}
          <div
            style={{
              padding: '14px 18px',
              borderBottom: '1px solid var(--border)',
              display: 'flex',
              flexDirection: 'column',
              gap: 10,
              background: '#f8fafc',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <BookOpen size={16} color="var(--accent)" />
                  <h3 style={{ fontSize: '0.95rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                    {drawerTab === 'context' ? 'Case Context & Transcripts' : 'Authorities & Document Excerpts'}
                  </h3>
                </div>
                <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 2 }}>
                  {drawerTab === 'context'
                    ? `${activeCase?.files.length || 0} document(s) & ${activeCase?.hearings.length || 0} hearing(s) loaded in context`
                    : `${activeCitations.length} cited source${activeCitations.length !== 1 ? 's' : ''} grounding this response`}
                </p>
              </div>

              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setCitationDrawerOpen(false)}
                style={{ padding: '4px 8px' }}
              >
                <X size={15} />
              </button>
            </div>

            {/* Drawer Mode Tabs */}
            <div style={{ display: 'flex', gap: 6 }}>
              {activeCase && (
                <button
                  type="button"
                  className={`btn btn-sm ${drawerTab === 'context' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setDrawerTab('context')}
                  style={{ fontSize: '0.72rem', padding: '4px 10px', flex: 1 }}
                >
                  <FileText size={13} />
                  <span>Case Context ({activeCase.files.length + activeCase.hearings.length})</span>
                </button>
              )}
              {activeCitations.length > 0 && (
                <button
                  type="button"
                  className={`btn btn-sm ${drawerTab === 'citations' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setDrawerTab('citations')}
                  style={{ fontSize: '0.72rem', padding: '4px 10px', flex: 1 }}
                >
                  <BookOpen size={13} />
                  <span>Citations ({activeCitations.length})</span>
                </button>
              )}
            </div>
          </div>

          {drawerTab === 'context' && activeCase ? (
            <div
              style={{
                flex: 1,
                overflowY: 'auto',
                padding: '16px',
                display: 'flex',
                flexDirection: 'column',
                gap: 16,
              }}
            >
              {/* Matter Brief */}
              <div
                style={{
                  padding: 12,
                  background: '#f8fafc',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                  <Briefcase size={14} color="var(--accent)" />
                  <span style={{ fontSize: '0.75rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                    Case Brief & Facts
                  </span>
                </div>
                <pre
                  style={{
                    fontSize: '0.75rem',
                    color: 'var(--text-secondary)',
                    lineHeight: 1.55,
                    whiteSpace: 'pre-wrap',
                    fontFamily: 'inherit',
                    margin: 0,
                  }}
                >
                  {stripLegacyContextAttachments(activeCase.contextText) || activeCase.description}
                </pre>
              </div>

              {/* Uploaded Documents & Extracted Text */}
              <div>
                <h4
                  style={{
                    fontSize: '0.74rem',
                    fontWeight: 800,
                    color: 'var(--text-secondary)',
                    textTransform: 'uppercase',
                    letterSpacing: '0.04em',
                    marginBottom: 8,
                  }}
                >
                  Uploaded Documents & Extracted Text ({activeCase.files.length})
                </h4>
                {activeCase.files.length === 0 ? (
                  <p style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                    No documents or media uploaded to this case yet.
                  </p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    {activeCase.files.map((file) => {
                      const isSelectedItem = selectedContextItemId === file.id;
                      const extracted = file.extractedText?.trim() || '';
                      return (
                        <div
                          key={file.id}
                          ref={(el) => {
                            contextItemRefs.current[file.id] = el;
                          }}
                          style={{
                            padding: 12,
                            background: isSelectedItem ? '#eff6ff' : '#ffffff',
                            border: isSelectedItem ? '2px solid var(--accent)' : '1px solid var(--border)',
                            borderRadius: 'var(--radius)',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
                            <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)', wordBreak: 'break-word' }}>
                              {file.name}
                            </span>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
                              <span style={{ fontSize: '0.64rem', color: extracted ? '#15803d' : '#b45309', fontWeight: 700 }}>
                                {extracted ? `${extracted.length} chars` : 'No text'}
                              </span>
                              <span className="badge badge-info" style={{ fontSize: '0.64rem', textTransform: 'uppercase' }}>
                                {file.type}
                              </span>
                            </div>
                          </div>
                          <div
                            style={{
                              background: '#f8fafc',
                              border: '1px solid var(--border-light)',
                              borderRadius: 'var(--radius-sm)',
                              padding: 10,
                              fontSize: '0.75rem',
                              lineHeight: 1.55,
                              color: 'var(--text-secondary)',
                              fontFamily: 'monospace',
                              whiteSpace: 'pre-wrap',
                              maxHeight: 200,
                              overflowY: 'auto',
                            }}
                          >
                            {extracted || '(No extracted text available)'}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Court Hearing Transcripts */}
              <div>
                <h4
                  style={{
                    fontSize: '0.74rem',
                    fontWeight: 800,
                    color: 'var(--text-secondary)',
                    textTransform: 'uppercase',
                    letterSpacing: '0.04em',
                    marginBottom: 8,
                  }}
                >
                  Court Hearing Transcripts ({activeCase.hearings.length})
                </h4>
                {activeCase.hearings.length === 0 ? (
                  <p style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                    No recorded court hearings for this case yet.
                  </p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    {activeCase.hearings.map((hearing) => {
                      const isSelectedItem = selectedContextItemId === hearing.id;
                      const transcript = hearing.transcript?.trim() || '';
                      return (
                        <div
                          key={hearing.id}
                          ref={(el) => {
                            contextItemRefs.current[hearing.id] = el;
                          }}
                          style={{
                            padding: 12,
                            background: isSelectedItem ? '#eef2ff' : '#ffffff',
                            border: isSelectedItem ? '2px solid #4f46e5' : '1px solid var(--border)',
                            borderLeft: isSelectedItem ? '4px solid #4f46e5' : '3px solid var(--accent)',
                            borderRadius: 'var(--radius)',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
                            <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                              {hearing.title}
                            </span>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
                              <span style={{ fontSize: '0.64rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                                {hearing.durationSeconds}s • {transcript.length} chars
                              </span>
                              <span className="badge badge-accent" style={{ fontSize: '0.64rem' }}>
                                {hearing.date}
                              </span>
                            </div>
                          </div>
                          <div
                            style={{
                              background: '#f8fafc',
                              border: '1px solid var(--border-light)',
                              borderRadius: 'var(--radius-sm)',
                              padding: 10,
                              fontSize: '0.76rem',
                              lineHeight: 1.6,
                              color: 'var(--text-secondary)',
                              whiteSpace: 'pre-wrap',
                              maxHeight: 220,
                              overflowY: 'auto',
                            }}
                          >
                            {transcript || '(No transcript available)'}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          ) : (
            <>
              {/* Scroller Controls Toolbar */}
              <div
                style={{
                  padding: '8px 16px',
                  borderBottom: '1px solid var(--border-light)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  background: '#ffffff',
                }}
              >
                <span style={{ fontSize: '0.72rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
                  Jump to Citation:
                </span>

                <div style={{ display: 'flex', gap: 4 }}>
                  {activeCitations.map((_, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => scrollToCitation(i)}
                      style={{
                        width: 26,
                        height: 26,
                        borderRadius: 4,
                        border: '1px solid var(--border)',
                        background: highlightedIndex === i ? 'var(--accent)' : '#f8fafc',
                        color: highlightedIndex === i ? '#ffffff' : 'var(--text-secondary)',
                        fontSize: '0.72rem',
                        fontWeight: 700,
                        cursor: 'pointer',
                      }}
                    >
                      [{i + 1}]
                    </button>
                  ))}
                </div>

                <div style={{ display: 'flex', gap: 4 }}>
                  <button
                    type="button"
                    className="btn btn-sm btn-secondary"
                    disabled={highlightedIndex <= 0}
                    onClick={() => scrollToCitation(Math.max(0, highlightedIndex - 1))}
                    style={{ padding: '4px 6px' }}
                    title="Previous citation"
                  >
                    <ChevronUp size={14} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-secondary"
                    disabled={highlightedIndex >= activeCitations.length - 1}
                    onClick={() => scrollToCitation(Math.min(activeCitations.length - 1, highlightedIndex + 1))}
                    style={{ padding: '4px 6px' }}
                    title="Next citation"
                  >
                    <ChevronDown size={14} />
                  </button>
                </div>
              </div>

              {/* Citations Scroll List */}
              <div
                style={{
                  flex: 1,
                  overflowY: 'auto',
                  padding: '16px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 14,
                }}
              >
                {activeCitations.map((cit, idx) => {
                  const isSelected = highlightedIndex === idx;
                  const excerpt = cit.text_excerpt || '';
                  const score = cit.relevance_score ?? 1.0;
                  const searchUrl = `https://indiankanoon.org/search/?formInput=${encodeURIComponent(excerpt.slice(0, 70))}`;

                  return (
                    <div
                      key={idx}
                      ref={(el) => {
                        citationRefs.current[idx] = el;
                      }}
                      onClick={() => setHighlightedIndex(idx)}
                      className="fade-in"
                      style={{
                        background: isSelected ? '#eff6ff' : '#ffffff',
                        border: isSelected ? '2px solid var(--accent)' : '1px solid var(--border)',
                        borderRadius: 'var(--radius)',
                        padding: 14,
                        boxShadow: isSelected ? 'var(--shadow-sm)' : 'none',
                        cursor: 'pointer',
                        transition: 'all 0.15s ease',
                      }}
                    >
                      {/* Card Meta */}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span
                            className={isSelected ? 'badge badge-primary' : 'badge badge-info'}
                            style={{ fontSize: '0.68rem', fontWeight: 800 }}
                          >
                            Citation [{idx + 1}]
                          </span>
                          <span className="badge badge-accent" style={{ fontSize: '0.65rem' }}>
                            {cit.source_modality || 'Legal Source'}
                          </span>
                        </div>

                        <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                          Relevance: {(score * 100).toFixed(0)}%
                        </span>
                      </div>

                      {/* Excerpt Body with Highlighting */}
                      <div
                        style={{
                          fontSize: '0.8rem',
                          lineHeight: 1.55,
                          color: isSelected ? '#0f172a' : 'var(--text-secondary)',
                          background: isSelected ? '#ffffff' : '#f8fafc',
                          padding: 10,
                          borderRadius: 'var(--radius-sm)',
                          border: '1px solid var(--border-light)',
                          fontFamily: 'monospace',
                          whiteSpace: 'pre-wrap',
                          marginBottom: 10,
                        }}
                      >
                        {excerpt}
                      </div>

                      {/* Verification & Bare Act Link */}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <a
                          href={searchUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="btn btn-sm btn-secondary"
                          style={{ fontSize: '0.7rem', padding: '3px 8px', display: 'flex', alignItems: 'center', gap: 4 }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <span>Search on Indian Kanoon</span>
                          <ExternalLink size={11} />
                        </a>

                        {isSelected && (
                          <span style={{ fontSize: '0.68rem', color: 'var(--accent)', fontWeight: 700 }}>
                            ● Active in Context
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}

                {/* Matter Context Summary in Drawer */}
                {activeCase && (
                  <div
                    style={{
                      marginTop: 10,
                      padding: 14,
                      background: '#f8fafc',
                      border: '1px dashed var(--border)',
                      borderRadius: 'var(--radius)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, marginBottom: 6 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <FileText size={14} color="var(--accent)" />
                        <span style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                          Full Case Context ({activeCase.files.length} files, {activeCase.hearings.length} hearings)
                        </span>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        onClick={() => openContextDrawerForItem()}
                        style={{ fontSize: '0.66rem', padding: '2px 8px' }}
                      >
                        Inspect All →
                      </button>
                    </div>
                    <pre
                      style={{
                        fontSize: '0.72rem',
                        color: 'var(--text-secondary)',
                        lineHeight: 1.5,
                        whiteSpace: 'pre-wrap',
                        fontFamily: 'inherit',
                        maxHeight: 140,
                        overflowY: 'auto',
                        margin: 0,
                      }}
                    >
                      {activeDocContext || caseContextText || activeCase.description}
                    </pre>
                  </div>
                )}
              </div>
            </>
          )}
        </aside>
      )}
    </div>
  );
}

// ─── ChatBubble Component ──────────────────────────────────────────────────

function ChatBubble({
  message,
  onInspectCitations,
}: {
  message: Message;
  onInspectCitations?: (citations: Citation[]) => void;
}) {
  const isUser = message.role === 'user';
  const isSystem = message.role === 'system';

  if (isSystem) {
    return (
      <div
        className="fade-in"
        style={{
          background: '#ffffff',
          borderRadius: 'var(--radius)',
          padding: '16px 20px',
          borderLeft: '4px solid var(--accent)',
          borderTop: '1px solid var(--border)',
          borderRight: '1px solid var(--border)',
          borderBottom: '1px solid var(--border)',
          boxShadow: 'var(--shadow-xs)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
          <Scale size={16} color="var(--accent)" />
          <span style={{ fontWeight: 800, fontSize: '0.8rem', color: 'var(--accent)' }}>
            System Dispatch
          </span>
        </div>
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', lineHeight: 1.65 }}>
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>
      </div>
    );
  }

  const citations = message.answer?.citations || [];

  return (
    <div
      className="fade-in"
      style={{
        display: 'flex',
        gap: 10,
        alignItems: 'flex-start',
        flexDirection: isUser ? 'row-reverse' : 'row',
      }}
    >
      {/* Avatar */}
      <div
        style={{
          width: 34,
          height: 34,
          borderRadius: '50%',
          background: isUser ? 'var(--accent)' : '#0f172a',
          color: '#ffffff',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
          boxShadow: 'var(--shadow-xs)',
        }}
      >
        {isUser ? <User size={16} /> : <Bot size={16} />}
      </div>

      {/* Message Content Container */}
      <div
        style={{
          maxWidth: '84%',
          background: isUser ? '#1e3a8a' : '#ffffff',
          color: isUser ? '#ffffff' : 'var(--text-primary)',
          borderRadius: 'var(--radius)',
          padding: isUser ? '12px 16px' : '18px 20px',
          border: isUser ? 'none' : '1px solid var(--border)',
          boxShadow: 'var(--shadow-xs)',
        }}
      >
        {message.caseTag && (
          <div
            style={{
              marginBottom: 8,
              fontSize: '0.68rem',
              fontWeight: 700,
              color: isUser ? '#bfdbfe' : 'var(--accent)',
              display: 'flex',
              alignItems: 'center',
              gap: 4,
            }}
          >
            <Briefcase size={11} />
            <span>Matter: {message.caseTag}</span>
          </div>
        )}

        {/* Structured legal answer or markdown text */}
        {message.answer || message.formatted ? (
          <div>
            <ResultDisplay answer={message.answer} formatted={message.formatted} />

            {/* Quick action button to trigger the right-side citation inspector drawer */}
            {citations.length > 0 && onInspectCitations && (
              <div style={{ marginTop: 12, borderTop: '1px solid var(--border-light)', paddingTop: 10 }}>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={() => onInspectCitations(citations)}
                  style={{
                    fontSize: '0.74rem',
                    padding: '5px 12px',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6,
                    color: 'var(--accent)',
                    fontWeight: 700,
                  }}
                >
                  <BookOpen size={13} />
                  <span>Inspect & Scroll All {citations.length} Citations in Document Panel →</span>
                </button>
              </div>
            )}
          </div>
        ) : (
          <div
            style={{
              fontSize: '0.88rem',
              lineHeight: 1.65,
              color: isUser ? '#ffffff' : 'var(--text-primary)',
            }}
          >
            <ReactMarkdown>{message.content}</ReactMarkdown>
          </div>
        )}

        {/* Timestamp */}
        <div
          style={{
            marginTop: 8,
            fontSize: '0.65rem',
            color: isUser ? '#93c5fd' : 'var(--text-muted)',
            textAlign: isUser ? 'right' : 'left',
          }}
        >
          {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          {message.processingTime && ` • ${message.processingTime.toFixed(2)}s`}
        </div>
      </div>
    </div>
  );
}
