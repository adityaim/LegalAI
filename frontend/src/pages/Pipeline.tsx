import { useState, useCallback } from 'react';
import FileUpload from '../components/FileUpload';
import PipelineStepper from '../components/PipelineStepper';
import ConfidenceMeter from '../components/ConfidenceMeter';
import ResultDisplay from '../components/ResultDisplay';
import DocumentBoxViewer from '../components/DocumentBoxViewer';
import {
  processOCR,
  processHTR,
  processASR,
  fuseModalities,
  ragIngest,
  ragQuery,
  llmReason,
  formatResponse,
} from '../services/api';
import type {
  PipelineStep,
  OCRResult,
  HTRResult,
  ASRResult,
  FusedDocument,
  RetrievalResult,
  LegalAnswer,
  FormattedResponse,
} from '../types';
import {
  Play,
  RotateCcw,
  FileText,
  Mic,
  PenTool,
  Merge,
  Database,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
} from 'lucide-react';

export default function Pipeline() {
  // ─── State ───────────────────────────────────────────────────────────
  const [currentStep, setCurrentStep] = useState<PipelineStep>('idle');
  const [completedSteps, setCompletedSteps] = useState<PipelineStep[]>([]);
  const [skippedSteps, setSkippedSteps] = useState<PipelineStep[]>([]);
  const [error, setError] = useState<string | null>(null);

  // files
  const [docFile, setDocFile] = useState<File | null>(null);
  const [handwritingFile, setHandwritingFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [typedText, setTypedText] = useState('');

  // query
  const [legalQuery, setLegalQuery] = useState('');

  // settings
  const [lang, setLang] = useState('en');
  const [ocrEngine, setOcrEngine] = useState('paddle');
  const [showSettings, setShowSettings] = useState(false);

  // results
  const [ocrResult, setOcrResult] = useState<OCRResult | null>(null);
  const [htrResult, setHtrResult] = useState<HTRResult | null>(null);
  const [asrResult, setAsrResult] = useState<ASRResult | null>(null);
  const [fusedDoc, setFusedDoc] = useState<FusedDocument | null>(null);
  const [retrievalResult, setRetrievalResult] = useState<RetrievalResult | null>(null);
  const [legalAnswer, setLegalAnswer] = useState<LegalAnswer | null>(null);
  const [formattedResponse, setFormattedResponse] = useState<FormattedResponse | null>(null);

  // ─── Helpers ─────────────────────────────────────────────────────────
  const markComplete = (step: PipelineStep) => {
    setCompletedSteps((prev) => [...prev, step]);
  };

  const markSkipped = (step: PipelineStep) => {
    setSkippedSteps((prev) => [...prev, step]);
  };

  const hasAnyInput = docFile || handwritingFile || audioFile || typedText.trim();

  // ─── Run Pipeline ───────────────────────────────────────────────────
  const runPipeline = useCallback(async () => {
    if (!hasAnyInput && !legalQuery.trim()) return;

    setError(null);
    setCompletedSteps([]);
    setSkippedSteps([]);
    setOcrResult(null);
    setHtrResult(null);
    setAsrResult(null);
    setFusedDoc(null);
    setRetrievalResult(null);
    setLegalAnswer(null);
    setFormattedResponse(null);

    try {
      let ocr: OCRResult | null = null;
      let htr: HTRResult | null = null;
      let asr: ASRResult | null = null;

      // ── Step 1: OCR ──────────────────────────────────────────────────
      if (docFile) {
        setCurrentStep('ocr');
        ocr = await processOCR(docFile, lang, ocrEngine);
        setOcrResult(ocr);
        markComplete('ocr');
      } else {
        markSkipped('ocr');
      }

      // ── Step 2: HTR ──────────────────────────────────────────────────
      if (handwritingFile) {
        setCurrentStep('htr');
        htr = await processHTR(handwritingFile, lang);
        setHtrResult(htr);
        markComplete('htr');
      } else {
        markSkipped('htr');
      }

      // ── Step 3: ASR ──────────────────────────────────────────────────
      if (audioFile) {
        setCurrentStep('asr');
        asr = await processASR(audioFile, lang);
        setAsrResult(asr);
        markComplete('asr');
      } else {
        markSkipped('asr');
      }

      // ── Step 4: Fusion ───────────────────────────────────────────────
      setCurrentStep('fusion');
      const fusionBody: Record<string, unknown> = {};
      if (ocr) fusionBody.ocr_result = ocr;
      if (htr) fusionBody.htr_result = htr;
      if (asr) fusionBody.asr_result = asr;
      if (typedText.trim()) fusionBody.typed_text = typedText.trim();

      // If only a query is provided with no files
      if (Object.keys(fusionBody).length === 0) {
        fusionBody.typed_text = legalQuery;
      }

      const fused = await fuseModalities(fusionBody);
      setFusedDoc(fused);
      markComplete('fusion');

      // ── Step 5: RAG Ingest ───────────────────────────────────────────
      setCurrentStep('rag_ingest');
      await ragIngest(fused as unknown as Record<string, unknown>);
      markComplete('rag_ingest');

      // ── Step 6: RAG Query ────────────────────────────────────────────
      const query = legalQuery.trim() || typedText.trim() || 'Summarize the legal document';
      setCurrentStep('rag_query');
      const retrieval = await ragQuery(query);
      setRetrievalResult(retrieval);
      markComplete('rag_query');

      // ── Step 7: LLM Reasoning ────────────────────────────────────────
      setCurrentStep('llm');
      const answer = await llmReason({
        query,
        fused_document_text: fused.fused_text,
        retrieval_context: retrieval.chunks
          .map((c, i) => `[${i + 1}] source=${c.source_modality} score=${c.score?.toFixed(3) ?? 'n/a'}\n${c.text}`)
          .join('\n\n'),
        language: fused.primary_language,
        detected_intent: fused.detected_intent,
      });
      setLegalAnswer(answer);
      markComplete('llm');

      // ── Step 8: Response Format ──────────────────────────────────────
      setCurrentStep('response');
      const formatted = await formatResponse(
        answer as unknown as Record<string, unknown>,
        'markdown'
      );
      setFormattedResponse(formatted);
      markComplete('response');

      setCurrentStep('done');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Pipeline failed';
      setError(msg);
      setCurrentStep('error');
    }
  }, [docFile, handwritingFile, audioFile, typedText, legalQuery, lang, ocrEngine, hasAnyInput]);

  // ─── Reset ──────────────────────────────────────────────────────────
  const reset = () => {
    setCurrentStep('idle');
    setCompletedSteps([]);
    setSkippedSteps([]);
    setError(null);
    setDocFile(null);
    setHandwritingFile(null);
    setAudioFile(null);
    setTypedText('');
    setLegalQuery('');
    setOcrResult(null);
    setHtrResult(null);
    setAsrResult(null);
    setFusedDoc(null);
    setRetrievalResult(null);
    setLegalAnswer(null);
    setFormattedResponse(null);
  };

  const isRunning = !['idle', 'done', 'error'].includes(currentStep);

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, letterSpacing: '-0.02em' }}>
            Document Pipeline
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: 4 }}>
            Upload documents, audio, or type queries — process through all 7 modules
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button className="btn btn-secondary" onClick={reset} disabled={isRunning}>
            <RotateCcw size={16} /> Reset
          </button>
          <button
            className="btn btn-primary"
            onClick={runPipeline}
            disabled={isRunning || (!hasAnyInput && !legalQuery.trim())}
          >
            {isRunning ? (
              <>
                <div className="spinner" style={{ width: 14, height: 14, borderWidth: 2 }} />
                Processing…
              </>
            ) : (
              <>
                <Play size={16} /> Run Pipeline
              </>
            )}
          </button>
        </div>
      </div>

      {/* Pipeline stepper */}
      <div className="card" style={{ marginBottom: 24 }}>
        <PipelineStepper
          currentStep={currentStep}
          completedSteps={completedSteps}
          skippedSteps={skippedSteps}
        />
      </div>

      {/* Error */}
      {error && (
        <div
          style={{
            background: 'var(--danger-soft)',
            border: '1px solid var(--danger)',
            borderRadius: 'var(--radius-sm)',
            padding: '12px 16px',
            marginBottom: 24,
            display: 'flex',
            alignItems: 'center',
            gap: 10,
          }}
        >
          <AlertTriangle size={18} color="var(--danger)" />
          <span style={{ color: 'var(--danger)', fontSize: '0.85rem' }}>{error}</span>
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
        {/* Left: Inputs */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <h3 style={{ fontSize: '0.9rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
            Input Sources
          </h3>

          {/* Upload areas */}
          <FileUpload
            onFileSelect={setDocFile}
            accept={{
              'application/pdf': ['.pdf'],
              'image/*': ['.jpg', '.jpeg', '.png', '.tiff', '.webp'],
            }}
            label={docFile ? `📄 ${docFile.name}` : 'PDF / Image Document'}
            description="Upload a legal PDF or scanned image (OCR Module)"
            icon="document"
            disabled={isRunning}
          />

          <FileUpload
            onFileSelect={setHandwritingFile}
            accept={{ 'image/*': ['.jpg', '.jpeg', '.png', '.tiff', '.webp'] }}
            label={handwritingFile ? `✍️ ${handwritingFile.name}` : 'Handwriting Image'}
            description="Upload a document with handwritten annotations (HTR Module)"
            icon="image"
            disabled={isRunning}
          />

          <FileUpload
            onFileSelect={setAudioFile}
            accept={{ 'audio/*': ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.webm'] }}
            label={audioFile ? `🎙️ ${audioFile.name}` : 'Audio Recording'}
            description="Upload a legal proceeding recording (ASR Module)"
            icon="audio"
            disabled={isRunning}
          />

          {/* Typed text */}
          <div>
            <label>Typed Text / Context</label>
            <textarea
              className="textarea"
              value={typedText}
              onChange={(e) => setTypedText(e.target.value)}
              placeholder="Optionally type additional context or notes…"
              disabled={isRunning}
            />
          </div>

          {/* Legal query */}
          <div>
            <label>Legal Query *</label>
            <textarea
              className="textarea"
              value={legalQuery}
              onChange={(e) => setLegalQuery(e.target.value)}
              placeholder="e.g. What is the punishment under Section 138 NI Act?"
              disabled={isRunning}
              style={{ minHeight: 70 }}
            />
          </div>

          {/* Settings */}
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => setShowSettings(!showSettings)}
            style={{ alignSelf: 'flex-start' }}
          >
            {showSettings ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            Engine Settings
          </button>

          {showSettings && (
            <div
              className="card"
              style={{
                display: 'grid',
                gridTemplateColumns: '1fr 1fr',
                gap: 12,
                padding: 16,
              }}
            >
              <div>
                <label>Language</label>
                <select
                  className="select"
                  value={lang}
                  onChange={(e) => setLang(e.target.value)}
                >
                  <option value="en">English</option>
                  <option value="hi">Hindi</option>
                  <option value="en+hi">English + Hindi</option>
                </select>
              </div>
              <div>
                <label>OCR Engine</label>
                <select
                  className="select"
                  value={ocrEngine}
                  onChange={(e) => setOcrEngine(e.target.value)}
                >
                  <option value="paddle">PaddleOCR</option>
                  <option value="tesseract">Tesseract</option>
                </select>
              </div>
            </div>
          )}
        </div>

        {/* Right: Results */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <h3 style={{ fontSize: '0.9rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
            Pipeline Results
          </h3>

          {/* Intermediate results */}
          {ocrResult && (
            <ResultCard
              title="OCR Result"
              icon={<FileText size={16} />}
              color="var(--accent)"
            >
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                <MiniStat label="Pages" value={ocrResult.pages} />
                <MiniStat label="Blocks" value={ocrResult.blocks.length} />
                <MiniStat label="Doc Type" value={ocrResult.metadata?.doc_type || '—'} />
                <MiniStat label="Time" value={`${ocrResult.processing_time_s.toFixed(2)}s`} />
              </div>
              <div style={{ marginTop: 8 }}>
                <ConfidenceMeter
                  value={
                    ocrResult.blocks.length > 0
                      ? ocrResult.blocks.reduce((s, b) => s + b.confidence, 0) /
                        ocrResult.blocks.length
                      : 0
                  }
                  size="sm"
                />
              </div>
            </ResultCard>
          )}

          {htrResult && (
            <ResultCard
              title="HTR Result"
              icon={<PenTool size={16} />}
              color="#8b5cf6"
            >
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                <MiniStat label="Regions" value={htrResult.regions.length} />
                <MiniStat label="Low Conf" value={htrResult.low_confidence_regions} />
                <MiniStat label="Time" value={`${htrResult.processing_time_s.toFixed(2)}s`} />
              </div>
            </ResultCard>
          )}

          {asrResult && (
            <ResultCard
              title="ASR Result"
              icon={<Mic size={16} />}
              color="#a855f7"
            >
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                <MiniStat label="Segments" value={asrResult.segments.length} />
                <MiniStat label="Language" value={asrResult.language} />
                <MiniStat label="Intent" value={asrResult.intent} />
                <MiniStat label="Duration" value={`${asrResult.duration_s.toFixed(1)}s`} />
              </div>
            </ResultCard>
          )}

          {fusedDoc && (
            <ResultCard title="Fusion" icon={<Merge size={16} />} color="#3b82f6">
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                <MiniStat label="Modalities" value={fusedDoc.modalities.length} />
                <MiniStat label="Words" value={fusedDoc.total_word_count} />
                <MiniStat label="Intent" value={fusedDoc.detected_intent} />
                <MiniStat label="Flags" value={fusedDoc.review_flags.length} />
              </div>
            </ResultCard>
          )}

          {retrievalResult && (
            <ResultCard title="RAG Retrieval" icon={<Database size={16} />} color="#06b6d4">
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                <MiniStat label="Chunks" value={retrievalResult.chunks.length} />
                <MiniStat label="Searched" value={retrievalResult.total_chunks_searched} />
                <MiniStat
                  label="Top Score"
                  value={
                    retrievalResult.chunks[0]?.score?.toFixed(3) ?? '—'
                  }
                />
              </div>
            </ResultCard>
          )}

          {/* Feature 2: Document Bounding Box & Region Inspector */}
          {(ocrResult || htrResult) && (
            <DocumentBoxViewer ocrResult={ocrResult} htrResult={htrResult} />
          )}

          {/* Final answer */}
          {(legalAnswer || formattedResponse) && (
            <div className="card">
              <ResultDisplay answer={legalAnswer ?? undefined} formatted={formattedResponse ?? undefined} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ─── Sub-components ──────────────────────────────────────────────────────

function ResultCard({
  title,
  icon,
  color,
  children,
}: {
  title: string;
  icon: React.ReactNode;
  color: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className="card fade-in"
      style={{ borderLeft: `3px solid ${color}`, padding: 16 }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          marginBottom: 10,
          color,
        }}
      >
        {icon}
        <span style={{ fontWeight: 700, fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.03em' }}>
          {title}
        </span>
      </div>
      {children}
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string | number }) {
  return (
    <div>
      <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>
        {label}
      </div>
      <div style={{ fontSize: '0.9rem', fontWeight: 700, marginTop: 2 }}>{value}</div>
    </div>
  );
}
