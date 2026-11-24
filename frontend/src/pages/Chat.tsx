import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import ResultDisplay from '../components/ResultDisplay';
import AudioRecorder from '../components/AudioRecorder';
import { useCase } from '../services/CaseContext';
import {
  fuseModalities,
  ragIngest,
  ragQuery,
  llmReason,
  formatResponse,
} from '../services/api';
import type { LegalAnswer, FormattedResponse } from '../types';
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
  Languages,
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

export default function Chat() {
  const { cases, activeCase, setActiveCaseId } = useCase();

  // Language state (Feature 5: English ↔ Hindi)
  const [selectedLanguage, setSelectedLanguage] = useState<'en' | 'hi'>('en');

  const [messages, setMessages] = useState<Message[]>([
    {
      id: 'welcome',
      role: 'system',
      content:
        '### ⚖️ Legal AI Assistant\n' +
        'Grounded multi-tier legal reasoning powered by **Fusion + RAG + LLM Reasoning** with statutory citation verification.\n\n' +
        '**New Features Active:**\n' +
        '- **Multilingual Toggle (EN ↔ हिन्दी)**: Switch languages instantly in the toolbar for regional court matters.\n' +
        '- **Formal Pleading Export**: One-click print formatted to Indian court margins and pleading standards.\n' +
        '- **Live Voice Dictation**: Real-time speech preview before submitting.',
      timestamp: new Date(),
    },
  ]);
  const [input, setInput] = useState('');
  const [liveVoicePreview, setLiveVoicePreview] = useState<string>('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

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
    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setLiveVoicePreview('');
    setIsLoading(true);

    try {
      const startTime = performance.now();

      // 1. Prepare typed context (incorporating Active Case brief if present)
      let combinedTypedText = query;
      if (activeCase && activeCase.contextText) {
        combinedTypedText = `${activeCase.contextText}\n\n[USER INQUIRY]\n${query}\n[/USER INQUIRY]`;
      }

      // 2. Fuse (typed text + case context)
      const fused = await fuseModalities({ typed_text: combinedTypedText });

      // 3. Ingest into RAG Vector Store
      await ragIngest(fused as unknown as Record<string, unknown>);

      // 4. Query RAG (retrieve top citations)
      const retrieval = await ragQuery(query, 5);

      // 5. LLM Reasoning with statutory grounding and target language
      const answer = await llmReason({
        query,
        fused_document_text: fused.fused_text,
        retrieval_context: retrieval.chunks
          .map(
            (c, i) =>
              `[${i + 1}] source=${c.source_modality} score=${c.score?.toFixed(3) ?? 'n/a'}\n${c.text}`
          )
          .join('\n\n'),
        language: selectedLanguage,
        detected_intent: fused.detected_intent,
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

      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: unknown) {
      const errMsg = err instanceof Error ? err.message : 'An error occurred';
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'assistant',
          content: `⚠️ **Processing Error**: ${errMsg}\n\nEnsure backend is responding at \`http://127.0.0.1:8001\`.`,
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
    setMessages([
      {
        id: 'welcome',
        role: 'system',
        content: 'Chat history cleared. Enter a query or record audio to begin consultation.',
        timestamp: new Date(),
      },
    ]);
  };

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        height: 'calc(100vh - 64px)',
        maxWidth: 1100,
        margin: '0 auto',
      }}
    >
      {/* Executive Header & Case Context Selector */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          paddingBottom: 14,
          borderBottom: '1px solid var(--border)',
          marginBottom: 14,
          flexShrink: 0,
        }}
      >
        <div>
          <h2
            style={{
              fontSize: '1.4rem',
              fontWeight: 800,
              color: 'var(--text-primary)',
              letterSpacing: '-0.02em',
            }}
          >
            Legal Chat Assistant
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: 2 }}>
            Real-time multimodal consultation grounded in Indian case law and statutory codes
          </p>
        </div>

        {/* Feature 5: Multilingual & Case Scope Dropdown */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {/* Language Toggle */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 4, background: '#ffffff', border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: '2px 4px' }}>
            <button
              className={`btn btn-sm ${selectedLanguage === 'en' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setSelectedLanguage('en')}
              style={{ padding: '4px 8px', fontSize: '0.72rem' }}
            >
              EN
            </button>
            <button
              className={`btn btn-sm ${selectedLanguage === 'hi' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setSelectedLanguage('hi')}
              style={{ padding: '4px 8px', fontSize: '0.72rem' }}
            >
              हिन्दी
            </button>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Briefcase size={16} color="var(--accent)" />
            <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
              Matter:
            </span>
          </div>
          <div style={{ position: 'relative' }}>
            <select
              className="select"
              value={activeCase?.id || ''}
              onChange={(e) => setActiveCaseId(e.target.value || null)}
              style={{
                fontSize: '0.82rem',
                fontWeight: 600,
                padding: '6px 32px 6px 12px',
                height: 36,
                minWidth: 240,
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
          <button className="btn btn-secondary btn-sm" onClick={clearChat} title="Clear conversation">
            <Trash2 size={14} /> Clear
          </button>
        </div>
      </div>

      {/* Active Case Context Banner (if selected) */}
      {activeCase && (
        <div
          style={{
            background: 'var(--accent-soft)',
            border: '1px solid var(--accent-border)',
            borderRadius: 'var(--radius)',
            padding: '10px 16px',
            marginBottom: 14,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Info size={16} color="var(--accent)" />
            <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-primary)' }}>
              Scoping to <strong>{activeCase.title}</strong> ({activeCase.court}) — Context will be automatically fused into reasoning.
            </span>
          </div>
          <span className="badge badge-accent" style={{ fontSize: '0.7rem' }}>
            {activeCase.matterType}
          </span>
        </div>
      )}

      {/* Messages Scroll Area */}
      <div
        style={{
          flex: 1,
          overflowY: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: 16,
          paddingRight: 6,
          paddingBottom: 16,
        }}
      >
        {messages.map((msg) => (
          <ChatBubble key={msg.id} message={msg} />
        ))}

        {isLoading && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 12,
              padding: '16px 20px',
              background: '#ffffff',
              borderRadius: 'var(--radius)',
              border: '1px solid var(--border)',
              boxShadow: 'var(--shadow-xs)',
              alignSelf: 'flex-start',
            }}
          >
            <Loader2
              size={18}
              color="var(--accent)"
              style={{ animation: 'spin 1s linear infinite' }}
            />
            <span
              className="pulse"
              style={{
                fontSize: '0.84rem',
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

      {/* Input Tray with Live Voice-to-Text Visualization */}
      <div
        style={{
          flexShrink: 0,
          borderTop: '1px solid var(--border)',
          paddingTop: 12,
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
              padding: '8px 14px',
              marginBottom: 8,
              display: 'flex',
              alignItems: 'center',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#dc2626', fontWeight: 700, fontSize: '0.75rem', textTransform: 'uppercase' }}>
              <Radio size={14} className="spin" style={{ animation: 'spin 2s linear infinite' }} />
              Live Speaking:
            </div>
            <span style={{ fontSize: '0.85rem', color: '#1e293b', fontStyle: 'italic', fontWeight: 500 }}>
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
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              selectedLanguage === 'hi'
                ? 'अपना कानूनी प्रश्न पूछें… (उदा. 18 वर्ष से कम आयु के किशोर के अपराध के नियम क्या हैं?)'
                : activeCase
                ? `Ask a question regarding ${activeCase.title}… (Shift+Enter for newline)`
                : 'Ask any legal question… (e.g. "What are the rules for offences by minors under 18 in India?")'
            }
            disabled={isLoading}
            style={{
              border: 'none',
              outline: 'none',
              resize: 'none',
              fontSize: '0.9rem',
              color: 'var(--text-primary)',
              minHeight: 52,
              maxHeight: 120,
              fontFamily: 'inherit',
              padding: '4px 6px',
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
              <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                {liveVoicePreview ? 'Listening live…' : selectedLanguage === 'hi' ? 'हिन्दी वाक्-पहचान तैयार' : 'ASR Speech-to-Text ready'}
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <button
                className="btn btn-primary"
                onClick={() => sendMessageWithQuery(input)}
                disabled={isLoading || !input.trim()}
                style={{ padding: '8px 18px' }}
              >
                <span>Consult Counsel</span>
                <Send size={15} />
              </button>
            </div>
          </div>
        </div>

        <p
          style={{
            fontSize: '0.7rem',
            color: 'var(--text-muted)',
            marginTop: 8,
            textAlign: 'center',
          }}
        >
          Legal AI provides decision-support analysis with statutory citations. Always verify opinions before judicial filings.
        </p>
      </div>
    </div>
  );
}

// ─── ChatBubble Component ──────────────────────────────────────────────────

function ChatBubble({ message }: { message: Message }) {
  const isUser = message.role === 'user';
  const isSystem = message.role === 'system';

  if (isSystem) {
    return (
      <div
        className="fade-in"
        style={{
          background: '#ffffff',
          borderRadius: 'var(--radius)',
          padding: '18px 22px',
          borderLeft: '4px solid var(--accent)',
          borderTop: '1px solid var(--border)',
          borderRight: '1px solid var(--border)',
          borderBottom: '1px solid var(--border)',
          boxShadow: 'var(--shadow-xs)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
          <Scale size={16} color="var(--accent)" />
          <span style={{ fontWeight: 800, fontSize: '0.82rem', color: 'var(--accent)' }}>
            System Dispatch
          </span>
        </div>
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.7 }}>
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>
      </div>
    );
  }

  return (
    <div
      className="fade-in"
      style={{
        display: 'flex',
        gap: 12,
        alignItems: 'flex-start',
        flexDirection: isUser ? 'row-reverse' : 'row',
      }}
    >
      {/* Avatar */}
      <div
        style={{
          width: 36,
          height: 36,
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
        {isUser ? <User size={18} /> : <Bot size={18} />}
      </div>

      {/* Message Content Container */}
      <div
        style={{
          maxWidth: '82%',
          background: isUser ? '#1e3a8a' : '#ffffff',
          color: isUser ? '#ffffff' : 'var(--text-primary)',
          borderRadius: 'var(--radius)',
          padding: isUser ? '12px 18px' : '20px 22px',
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
          <ResultDisplay answer={message.answer} formatted={message.formatted} />
        ) : (
          <div
            style={{
              fontSize: '0.9rem',
              lineHeight: 1.7,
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
            fontSize: '0.68rem',
            color: isUser ? '#93c5fd' : 'var(--text-muted)',
            display: 'flex',
            gap: 8,
            justifyContent: isUser ? 'flex-end' : 'flex-start',
            fontWeight: 500,
          }}
        >
          <span>
            {message.timestamp.toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
            })}
          </span>
          {message.processingTime && (
            <span>· Pipeline took {message.processingTime.toFixed(2)}s</span>
          )}
        </div>
      </div>
    </div>
  );
}
