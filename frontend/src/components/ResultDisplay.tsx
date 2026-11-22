import ReactMarkdown from 'react-markdown';
import ConfidenceMeter from './ConfidenceMeter';
import { exportLegalDocument, downloadPlainText } from '../services/exportUtils';
import type { FormattedResponse, LegalAnswer } from '../types';
import {
  CheckCircle2,
  AlertTriangle,
  BookOpen,
  Clock,
  Shield,
  Tag,
  Printer,
  Download,
  ExternalLink,
} from 'lucide-react';

interface ResultDisplayProps {
  answer?: LegalAnswer;
  formatted?: FormattedResponse;
}

// Function to find known Indian statutory mentions and format them into search links
function renderIndianStatuteLinks(text: string) {
  // Common Indian statutory patterns
  const patterns = [
    { regex: /Section\s+(\d+[A-Z]?)\s+(of\s+the\s+)?(NI Act|Negotiable Instruments Act)/gi, act: 'Negotiable Instruments Act 1881' },
    { regex: /Section\s+(\d+[A-Z]?)\s+(of\s+the\s+)?(IPC|Indian Penal Code)/gi, act: 'Indian Penal Code 1860' },
    { regex: /Section\s+(\d+[A-Z]?)\s+(of\s+the\s+)?(CrPC|Code of Criminal Procedure)/gi, act: 'Code of Criminal Procedure 1973' },
    { regex: /Section\s+(\d+[A-Z]?)\s+(of\s+the\s+)?(JJ Act|Juvenile Justice Act)/gi, act: 'Juvenile Justice Act 2015' },
    { regex: /Article\s+(\d+[A-Z]?)\s+(of\s+the\s+)?Constitution/gi, act: 'Constitution of India' },
    { regex: /Section\s+(\d+[A-Z]?)\s+(of\s+the\s+)?(Indian Contract Act|Contract Act)/gi, act: 'Indian Contract Act 1872' },
  ];

  return text;
}

export default function ResultDisplay({ answer, formatted }: ResultDisplayProps) {
  const data = formatted || answer;
  if (!data) return null;

  const confidence = data.confidence;
  const isGrounded = data.is_grounded;
  const reviewRequired = data.review_required;
  const citations = 'citations' in data ? data.citations : [];
  const answerText = formatted?.answer ?? (answer?.answer_text || '');
  const query = data.query;

  const handlePrintPleading = () => {
    exportLegalDocument(
      `Legal Opinion — ${query.slice(0, 40)}`,
      answerText,
      citations.map((c) => ({
        source_modality: 'source_modality' in c ? (c as { source_modality: string }).source_modality : 'Citation',
        text_excerpt: 'text_excerpt' in c ? (c as { text_excerpt: string }).text_excerpt : '',
      }))
    );
  };

  const handleDownloadTxt = () => {
    downloadPlainText(`legal_opinion_${Date.now()}.txt`, `${query}\n\n${'='.repeat(50)}\n\n${answerText}`);
  };

  return (
    <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Header badges and Export Actions */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          <span className={`badge ${isGrounded ? 'badge-success' : 'badge-warning'}`}>
            {isGrounded ? (
              <><Shield size={12} /> Grounded</>
            ) : (
              <><AlertTriangle size={12} /> Ungrounded</>
            )}
          </span>
          {reviewRequired && (
            <span className="badge badge-warning">
              <AlertTriangle size={12} /> Review Required
            </span>
          )}
          <span className="badge badge-info">
            <BookOpen size={12} /> {citations.length} Citation{citations.length !== 1 ? 's' : ''}
          </span>
          {'processing_time_s' in data && (
            <span className="badge badge-accent">
              <Clock size={12} /> {(data.processing_time_s as number).toFixed(2)}s
            </span>
          )}
        </div>

        {/* Feature 1: Export Actions */}
        <div style={{ display: 'flex', gap: 6 }}>
          <button
            className="btn btn-sm btn-secondary"
            onClick={handlePrintPleading}
            title="Export as formal judicial pleading / Print"
          >
            <Printer size={13} /> Formal Print
          </button>
          <button
            className="btn btn-sm btn-secondary"
            onClick={handleDownloadTxt}
            title="Download Plain Text"
          >
            <Download size={13} /> Text
          </button>
        </div>
      </div>

      {/* Confidence */}
      <div>
        <label>Reasoning Confidence</label>
        <ConfidenceMeter value={confidence} />
      </div>

      {/* Query */}
      <div
        style={{
          background: '#f8fafc',
          borderRadius: 'var(--radius-sm)',
          padding: '10px 14px',
          borderLeft: '3px solid var(--accent)',
          border: '1px solid var(--border)',
          borderLeftWidth: 3,
        }}
      >
        <span
          style={{
            fontSize: '0.68rem',
            fontWeight: 700,
            color: 'var(--text-muted)',
            textTransform: 'uppercase',
            letterSpacing: '0.05em',
          }}
        >
          Inquiry
        </span>
        <p style={{ marginTop: 2, color: 'var(--text-secondary)', fontSize: '0.86rem' }}>{query}</p>
      </div>

      {/* Answer */}
      <div
        style={{
          background: '#ffffff',
          borderRadius: 'var(--radius)',
          padding: '18px 20px',
          border: '1px solid var(--border)',
          boxShadow: 'var(--shadow-xs)',
        }}
      >
        <div style={{ marginBottom: 12, display: 'flex', alignItems: 'center', gap: 8 }}>
          <CheckCircle2 size={16} color="var(--success)" />
          <span style={{ fontWeight: 800, fontSize: '0.88rem', color: 'var(--text-primary)' }}>
            Grounded Legal Opinion
          </span>
        </div>
        <div
          style={{
            lineHeight: 1.8,
            color: 'var(--text-secondary)',
            fontSize: '0.88rem',
          }}
        >
          <ReactMarkdown>{answerText}</ReactMarkdown>
        </div>
      </div>

      {/* Feature 3: Citations with Bare Act & India Kanoon Links */}
      {citations.length > 0 && (
        <div>
          <h4
            style={{
              fontSize: '0.75rem',
              fontWeight: 800,
              color: 'var(--text-secondary)',
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
              marginBottom: 10,
            }}
          >
            Authorities & Citations Cited
          </h4>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {citations.map((cit, idx) => {
              const excerpt = 'text_excerpt' in cit ? (cit as { text_excerpt: string }).text_excerpt : '';
              const score = 'relevance_score' in cit ? (cit as { relevance_score: number }).relevance_score : 1.0;
              const modality = 'source_modality' in cit ? (cit as { source_modality: string }).source_modality : 'Legal Source';

              const searchUrl = `https://indiankanoon.org/search/?formInput=${encodeURIComponent(excerpt.slice(0, 60))}`;

              return (
                <div
                  key={idx}
                  style={{
                    background: '#f8fafc',
                    borderRadius: 'var(--radius-sm)',
                    padding: '10px 14px',
                    border: '1px solid var(--border)',
                    borderLeft: '3px solid var(--info)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 12,
                  }}
                >
                  <div style={{ flex: 1 }}>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 2 }}>
                      <span className="badge badge-info" style={{ fontSize: '0.62rem' }}>
                        {'index' in cit ? `[${(cit as { index: number }).index}]` : `[${idx + 1}]`}
                      </span>
                      <span className="badge badge-accent" style={{ fontSize: '0.62rem' }}>
                        {modality}
                      </span>
                    </div>
                    <p style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', fontStyle: 'italic' }}>
                      {excerpt}
                    </p>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <a
                      href={searchUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="btn btn-sm btn-secondary"
                      style={{ padding: '4px 8px', fontSize: '0.7rem' }}
                      title="Search Case Law on Indian Kanoon"
                    >
                      <ExternalLink size={12} /> Kanoon
                    </a>
                    <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--info)' }}>
                      {score.toFixed(3)}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
