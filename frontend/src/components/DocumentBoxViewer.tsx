import { useState } from 'react';
import type { OCRBlock, OCRResult, HTRRegion, HTRResult } from '../types';
import { Layers, ZoomIn, ZoomOut, CheckCircle2, AlertTriangle, Eye } from 'lucide-react';

interface DocumentBoxViewerProps {
  ocrResult?: OCRResult | null;
  htrResult?: HTRResult | null;
  imagePreviewUrl?: string | null;
}

export default function DocumentBoxViewer({
  ocrResult,
  htrResult,
  imagePreviewUrl,
}: DocumentBoxViewerProps) {
  const [activeFilter, setActiveFilter] = useState<'all' | 'ocr' | 'htr' | 'review'>('all');
  const [selectedBlock, setSelectedBlock] = useState<{ text: string; confidence: number; type: string; review: boolean } | null>(null);

  const ocrBlocks = ocrResult?.blocks || [];
  const htrRegions = htrResult?.regions || [];

  const totalItems = ocrBlocks.length + htrRegions.length;
  const reviewItems =
    ocrBlocks.filter((b) => b.review_required).length +
    htrRegions.filter((r) => r.review_required).length;

  if (totalItems === 0) {
    return (
      <div
        className="card"
        style={{
          padding: 24,
          textAlign: 'center',
          color: 'var(--text-muted)',
          background: '#f8fafc',
          border: '1px dashed var(--border)',
        }}
      >
        <Layers size={24} style={{ margin: '0 auto 8px', opacity: 0.6 }} />
        <p style={{ fontSize: '0.85rem' }}>No document layout blocks or handwriting regions loaded yet.</p>
      </div>
    );
  }

  return (
    <div className="card fade-in" style={{ padding: 20 }}>
      {/* Header and Controls */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
        <div>
          <h4 style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)' }}>
            Document Layout & Bounding Box Inspector
          </h4>
          <p style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
            Hover or click any recognized block to inspect extraction confidence & coordinate boundary
          </p>
        </div>

        {/* Filter buttons */}
        <div style={{ display: 'flex', gap: 6 }}>
          <button
            className={`btn btn-sm ${activeFilter === 'all' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setActiveFilter('all')}
          >
            All ({totalItems})
          </button>
          <button
            className={`btn btn-sm ${activeFilter === 'ocr' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setActiveFilter('ocr')}
          >
            OCR ({ocrBlocks.length})
          </button>
          <button
            className={`btn btn-sm ${activeFilter === 'htr' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setActiveFilter('htr')}
          >
            Handwriting ({htrRegions.length})
          </button>
          <button
            className={`btn btn-sm ${activeFilter === 'review' ? 'btn-danger' : 'btn-secondary'}`}
            onClick={() => setActiveFilter('review')}
          >
            Needs Review ({reviewItems})
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: 16 }}>
        {/* Visual Box Simulation Canvas */}
        <div
          style={{
            minHeight: 280,
            background: '#ffffff',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius)',
            padding: 16,
            position: 'relative',
            overflow: 'auto',
            maxHeight: 380,
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <span
            style={{
              fontSize: '0.65rem',
              fontWeight: 700,
              color: 'var(--text-muted)',
              textTransform: 'uppercase',
              letterSpacing: '0.04em',
            }}
          >
            Simulated Page 1 Coordinates
          </span>

          {/* Render OCR Blocks */}
          {(activeFilter === 'all' || activeFilter === 'ocr' || activeFilter === 'review') &&
            ocrBlocks
              .filter((b) => (activeFilter === 'review' ? b.review_required : true))
              .map((block, idx) => (
                <div
                  key={`ocr-${idx}`}
                  onClick={() =>
                    setSelectedBlock({
                      text: block.text,
                      confidence: block.confidence,
                      type: `OCR: ${block.type}`,
                      review: block.review_required,
                    })
                  }
                  style={{
                    padding: '8px 12px',
                    borderRadius: 4,
                    border: `1.5px solid ${block.review_required ? '#f59e0b' : '#3b82f6'}`,
                    background: block.review_required ? 'rgba(245, 158, 11, 0.08)' : 'rgba(59, 130, 246, 0.06)',
                    cursor: 'pointer',
                    fontSize: '0.8rem',
                    color: 'var(--text-primary)',
                    transition: 'var(--transition)',
                  }}
                  title={`Confidence: ${block.confidence.toFixed(1)}%`}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.65rem', marginBottom: 2 }}>
                    <span style={{ fontWeight: 700, color: block.review_required ? '#d97706' : '#2563eb' }}>
                      [OCR #{idx + 1}] {block.type}
                    </span>
                    <span style={{ fontWeight: 600 }}>{block.confidence.toFixed(1)}%</span>
                  </div>
                  <div>{block.text}</div>
                </div>
              ))}

          {/* Render HTR Regions */}
          {(activeFilter === 'all' || activeFilter === 'htr' || activeFilter === 'review') &&
            htrRegions
              .filter((r) => (activeFilter === 'review' ? r.review_required : true))
              .map((region, idx) => (
                <div
                  key={`htr-${idx}`}
                  onClick={() =>
                    setSelectedBlock({
                      text: region.text,
                      confidence: region.confidence,
                      type: `Handwriting: ${region.type}`,
                      review: region.review_required,
                    })
                  }
                  style={{
                    padding: '8px 12px',
                    borderRadius: 4,
                    border: `1.5px solid ${region.review_required ? '#ef4444' : '#8b5cf6'}`,
                    background: region.review_required ? 'rgba(239, 68, 68, 0.08)' : 'rgba(139, 92, 246, 0.06)',
                    cursor: 'pointer',
                    fontSize: '0.8rem',
                    color: 'var(--text-primary)',
                    transition: 'var(--transition)',
                  }}
                  title={`Handwriting: ${region.confidence.toFixed(1)}%`}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.65rem', marginBottom: 2 }}>
                    <span style={{ fontWeight: 700, color: region.review_required ? '#dc2626' : '#7c3aed' }}>
                      [HTR #{idx + 1}] {region.type}
                    </span>
                    <span style={{ fontWeight: 600 }}>{region.confidence.toFixed(1)}%</span>
                  </div>
                  <div>{region.text}</div>
                </div>
              ))}
        </div>

        {/* Inspection Panel */}
        <div
          style={{
            background: '#f8fafc',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius)',
            padding: 16,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <h5 style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: 8 }}>
              Block Details & Inspector
            </h5>

            {selectedBlock ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', gap: 6 }}>
                  <span className="badge badge-info">{selectedBlock.type}</span>
                  <span className={`badge ${selectedBlock.review ? 'badge-warning' : 'badge-success'}`}>
                    {selectedBlock.confidence.toFixed(1)}% Confidence
                  </span>
                </div>

                <div
                  style={{
                    background: '#ffffff',
                    padding: 12,
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border)',
                    fontSize: '0.84rem',
                    lineHeight: 1.6,
                    color: 'var(--text-secondary)',
                    maxHeight: 180,
                    overflowY: 'auto',
                  }}
                >
                  {selectedBlock.text}
                </div>
              </div>
            ) : (
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Click on any document box on the left to inspect bounding coordinates, confidence metrics, and SymSpell corrections.
              </p>
            )}
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10, fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Threshold rule: Any region with confidence &lt; 70.0% is flagged for human QA verification.
          </div>
        </div>
      </div>
    </div>
  );
}
