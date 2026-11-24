import type { PipelineStep } from '../types';
import {
  FileText,
  PenTool,
  Mic,
  Merge,
  Database,
  Search,
  Brain,
  FileOutput,
  CheckCircle2,
  Loader2,
} from 'lucide-react';

const steps: { key: PipelineStep; label: string; icon: React.ReactNode }[] = [
  { key: 'ocr', label: 'OCR', icon: <FileText size={16} /> },
  { key: 'htr', label: 'HTR', icon: <PenTool size={16} /> },
  { key: 'asr', label: 'ASR', icon: <Mic size={16} /> },
  { key: 'fusion', label: 'Fusion', icon: <Merge size={16} /> },
  { key: 'rag_ingest', label: 'Ingest', icon: <Database size={16} /> },
  { key: 'rag_query', label: 'Retrieve', icon: <Search size={16} /> },
  { key: 'llm', label: 'LLM', icon: <Brain size={16} /> },
  { key: 'response', label: 'Format', icon: <FileOutput size={16} /> },
];

interface PipelineStepperProps {
  currentStep: PipelineStep;
  completedSteps: PipelineStep[];
  skippedSteps?: PipelineStep[];
}

export default function PipelineStepper({
  currentStep,
  completedSteps,
  skippedSteps = [],
}: PipelineStepperProps) {
  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 0,
        padding: '16px 0',
        overflowX: 'auto',
      }}
    >
      {steps.map((step, i) => {
        const isCompleted = completedSteps.includes(step.key);
        const isCurrent = currentStep === step.key;
        const isSkipped = skippedSteps.includes(step.key);

        let bgColor = 'var(--bg-elevated)';
        let borderColor = 'var(--border)';
        let textColor = 'var(--text-muted)';

        if (isCompleted) {
          bgColor = 'var(--success-soft)';
          borderColor = 'var(--success)';
          textColor = 'var(--success)';
        } else if (isCurrent) {
          bgColor = 'var(--accent-soft)';
          borderColor = 'var(--accent)';
          textColor = 'var(--accent)';
        } else if (isSkipped) {
          bgColor = 'var(--bg-elevated)';
          textColor = 'var(--text-muted)';
        }

        return (
          <div key={step.key} style={{ display: 'flex', alignItems: 'center' }}>
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: 6,
                minWidth: 72,
              }}
            >
              <div
                style={{
                  width: 36,
                  height: 36,
                  borderRadius: '50%',
                  border: `2px solid ${borderColor}`,
                  background: bgColor,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: textColor,
                  transition: 'var(--transition)',
                }}
              >
                {isCompleted ? (
                  <CheckCircle2 size={18} />
                ) : isCurrent ? (
                  <Loader2 size={18} className="spin" style={{ animation: 'spin 1s linear infinite' }} />
                ) : (
                  step.icon
                )}
              </div>
              <span
                style={{
                  fontSize: '0.65rem',
                  fontWeight: 600,
                  color: textColor,
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  opacity: isSkipped ? 0.5 : 1,
                }}
              >
                {step.label}
              </span>
            </div>
            {/* Connector line */}
            {i < steps.length - 1 && (
              <div
                style={{
                  width: 24,
                  height: 2,
                  background: isCompleted ? 'var(--success)' : 'var(--border)',
                  transition: 'var(--transition)',
                  flexShrink: 0,
                }}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
