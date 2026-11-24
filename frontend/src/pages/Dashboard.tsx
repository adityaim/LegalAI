import { useState, useEffect } from 'react';
import {
  Activity,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  FileText,
  PenTool,
  Mic,
  Merge,
  Database,
  Brain,
  FileOutput,
} from 'lucide-react';
import { checkAllHealth } from '../services/api';
import type { HealthStatus } from '../types';

const moduleInfo = [
  { key: 'ocr', name: 'OCR Document Reader', desc: 'PDF & image → structured text', icon: <FileText size={20} />, color: '#6366f1' },
  { key: 'htr', name: 'HTR Handwriting', desc: 'Handwriting region detection & recognition', icon: <PenTool size={20} />, color: '#8b5cf6' },
  { key: 'asr', name: 'ASR Voice-to-Text', desc: 'Audio / voice → transcript', icon: <Mic size={20} />, color: '#a855f7' },
  { key: 'fusion', name: 'Text Fusion', desc: 'Merge OCR + HTR + ASR → tagged context', icon: <Merge size={20} />, color: '#3b82f6' },
  { key: 'rag', name: 'RAG Pipeline', desc: 'Chunk → embed → store → retrieve', icon: <Database size={20} />, color: '#06b6d4' },
  { key: 'llm', name: 'LLM Reasoning', desc: 'Grounded legal QA with citations', icon: <Brain size={20} />, color: '#22c55e' },
  { key: 'response', name: 'Response Format', desc: 'Format → Markdown / HTML / Plain', icon: <FileOutput size={20} />, color: '#f59e0b' },
];

export default function Dashboard() {
  const [health, setHealth] = useState<Record<string, HealthStatus>>({});
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    checkAllHealth()
      .then(setHealth)
      .finally(() => setLoading(false));
  }, []);

  const refreshHealth = () => {
    setLoading(true);
    checkAllHealth()
      .then(setHealth)
      .finally(() => setLoading(false));
  };

  const totalModules = moduleInfo.length;
  const okCount = Object.values(health).filter((h) => h.status === 'ok').length;
  const degradedCount = Object.values(health).filter((h) => h.status === 'degraded').length;
  const unreachableCount = Object.values(health).filter((h) => h.status === 'unreachable').length;

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 32 }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, letterSpacing: '-0.02em' }}>
            System Dashboard
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: 4 }}>
            Monitor all 7 modules of the Legal AI pipeline
          </p>
        </div>
        <button className="btn btn-secondary" onClick={refreshHealth} disabled={loading}>
          <Activity size={16} />
          {loading ? 'Checking…' : 'Refresh'}
        </button>
      </div>

      {/* Stats row */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 32 }}>
        <StatCard label="Total Modules" value={totalModules} color="var(--accent)" />
        <StatCard label="Healthy" value={okCount} color="var(--success)" />
        <StatCard label="Degraded" value={degradedCount} color="var(--warning)" />
        <StatCard label="Unreachable" value={unreachableCount} color="var(--danger)" />
      </div>

      {/* Module grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))', gap: 16 }}>
        {moduleInfo.map((mod) => {
          const h = health[mod.key];
          const status = h?.status || (loading ? 'checking' : 'unknown');

          return (
            <div key={mod.key} className="card" style={{ display: 'flex', gap: 16 }}>
              <div
                style={{
                  width: 44,
                  height: 44,
                  borderRadius: 10,
                  background: `${mod.color}20`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: mod.color,
                  flexShrink: 0,
                }}
              >
                {mod.icon}
              </div>
              <div style={{ flex: 1 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                  <div>
                    <h3 style={{ fontSize: '0.9rem', fontWeight: 700 }}>{mod.name}</h3>
                    <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 2 }}>
                      {mod.desc}
                    </p>
                  </div>
                  <StatusBadge status={status} />
                </div>

                {/* Engine details */}
                {h?.engines && (
                  <div style={{ marginTop: 10, display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {Object.entries(h.engines as Record<string, { available: boolean; version?: string }>).map(
                      ([name, info]) => (
                        <span
                          key={name}
                          className={`badge ${info.available ? 'badge-success' : 'badge-danger'}`}
                          style={{ fontSize: '0.6rem' }}
                        >
                          {info.available ? '✓' : '✗'} {name}
                          {info.version ? ` ${info.version}` : ''}
                        </span>
                      )
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Architecture diagram */}
      <div
        className="card"
        style={{
          marginTop: 32,
          background: 'var(--bg-secondary)',
        }}
      >
        <h3 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: 16 }}>
          Pipeline Architecture
        </h3>
        <pre
          style={{
            fontSize: '0.75rem',
            color: 'var(--text-muted)',
            lineHeight: 1.8,
            fontFamily: 'monospace',
            overflow: 'auto',
          }}
        >
{`PDF / Image  →  [Module 1: OCR]  →  OCRResult
Handwriting  →  [Module 2: HTR]  →  HTRResult   →  [Module 4: Fusion]  →  FusedDocument
Audio        →  [Module 3: ASR]  →  ASRResult              │
Typed Query  ───────────────────────────────────────────────┘
                                                            │
                                              [Module 5: RAG]  →  Retrieved Chunks
                                                            │
                                              [Module 6: LLM]  →  LegalAnswer
                                                            │
                                              [Module 7: Response]  →  Formatted Output`}
        </pre>
      </div>
    </div>
  );
}

function StatCard({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="card" style={{ textAlign: 'center', padding: '20px 16px' }}>
      <div style={{ fontSize: '2rem', fontWeight: 800, color, lineHeight: 1 }}>{value}</div>
      <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 6, fontWeight: 600 }}>
        {label}
      </div>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  if (status === 'ok')
    return (
      <span className="badge badge-success">
        <CheckCircle2 size={12} /> OK
      </span>
    );
  if (status === 'degraded')
    return (
      <span className="badge badge-warning">
        <AlertTriangle size={12} /> Degraded
      </span>
    );
  if (status === 'unreachable')
    return (
      <span className="badge badge-danger">
        <XCircle size={12} /> Down
      </span>
    );
  if (status === 'checking')
    return (
      <span className="badge badge-accent">
        <div className="spinner" style={{ width: 10, height: 10, borderWidth: 1.5 }} />
      </span>
    );
  return <span className="badge badge-accent">?</span>;
}
