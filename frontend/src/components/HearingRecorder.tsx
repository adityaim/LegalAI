import { useState, useRef, useEffect } from 'react';
import { Mic, Square, AlertCircle, Loader2 } from 'lucide-react';
import { processASR } from '../services/api';
import { audioBufferToWav } from '../services/audioUtils';
import type { CaseHearing } from '../types';

interface HearingRecorderProps {
  caseId: string;
  onHearingRecorded: (hearing: CaseHearing) => void;
  onCancel: () => void;
}

export default function HearingRecorder({
  caseId,
  onHearingRecorded,
  onCancel,
}: HearingRecorderProps) {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [hearingTitle, setHearingTitle] = useState('Court Hearing Session');
  const [error, setError] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
        mediaRecorderRef.current.stop();
      }
    };
  }, []);

  const startHearingRecording = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunksRef.current = [];

      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((track) => track.stop());
        const rawBlob = new Blob(audioChunksRef.current);

        setIsTranscribing(true);
        try {
          // Decode raw browser audio and convert to 16kHz WAV format (soundfile compliant)
          const audioCtx = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)({
            sampleRate: 16000,
          });
          const arrayBuf = await rawBlob.arrayBuffer();
          const audioBuffer = await audioCtx.decodeAudioData(arrayBuf);
          const wavBlob = audioBufferToWav(audioBuffer);
          await audioCtx.close();

          const audioFile = new File([wavBlob], `hearing_${Date.now()}.wav`, {
            type: 'audio/wav',
          });

          const asrResult = await processASR(audioFile);
          const transcript = asrResult.transcript || 'No speech captured during hearing.';
          const newHearing: CaseHearing = {
            id: `hearing-${Date.now()}`,
            title: hearingTitle.trim() || 'Court Hearing Session',
            date: new Date().toISOString().split('T')[0],
            durationSeconds: recordingSeconds,
            transcript: transcript,
            intent: asrResult.intent,
            segmentsCount: asrResult.segments?.length || 0,
          };
          onHearingRecorded(newHearing);
        } catch (err: unknown) {
          const msg = err instanceof Error ? err.message : 'ASR processing failed';
          setError(`Transcription failed: ${msg}.`);
        } finally {
          setIsTranscribing(false);
        }
      };

      mediaRecorder.start();
      setIsRecording(true);
      setRecordingSeconds(0);

      timerRef.current = window.setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Permission denied';
      setError(`Microphone access error: ${msg}`);
      setIsRecording(false);
    }
  };

  const stopHearingRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
  };

  const formatTimer = (secs: number) => {
    const mins = Math.floor(secs / 60);
    const s = secs % 60;
    return `${mins.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  return (
    <div
      className="card fade-in"
      style={{
        border: '2px solid var(--accent-border)',
        background: '#ffffff',
        padding: 20,
        boxShadow: 'var(--shadow-md)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div
            style={{
              width: 12,
              height: 12,
              borderRadius: '50%',
              background: isRecording ? '#dc2626' : '#94a3b8',
            }}
            className={isRecording ? 'rec-pulse' : ''}
          />
          <h4 style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)' }}>
            Live Court Hearing Recorder
          </h4>
        </div>
        <span
          style={{
            fontSize: '1.2rem',
            fontFamily: 'monospace',
            fontWeight: 800,
            color: isRecording ? '#dc2626' : 'var(--text-muted)',
          }}
        >
          {formatTimer(recordingSeconds)}
        </span>
      </div>

      <div style={{ marginBottom: 14 }}>
        <label>Hearing Session Title</label>
        <input
          type="text"
          className="input"
          value={hearingTitle}
          onChange={(e) => setHearingTitle(e.target.value)}
          placeholder="e.g. Cross Examination of Plaintiff Witness / Final Arguments"
          disabled={isRecording || isTranscribing}
        />
      </div>

      {error && (
        <div
          style={{
            background: 'var(--danger-soft)',
            border: '1px solid var(--danger-border)',
            borderRadius: 'var(--radius-sm)',
            padding: '8px 12px',
            fontSize: '0.78rem',
            color: 'var(--danger)',
            marginBottom: 14,
            display: 'flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <AlertCircle size={14} /> {error}
        </div>
      )}

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={onCancel}
          disabled={isRecording || isTranscribing}
        >
          Cancel
        </button>

        <div style={{ display: 'flex', gap: 10 }}>
          {!isRecording && !isTranscribing && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={startHearingRecording}
            >
              <Mic size={16} /> Start Hearing
            </button>
          )}

          {isRecording && (
            <button
              type="button"
              className="btn btn-danger"
              onClick={stopHearingRecording}
            >
              <Square size={16} fill="currentColor" /> Conclude & Transcribe
            </button>
          )}

          {isTranscribing && (
            <button type="button" className="btn btn-secondary" disabled>
              <Loader2 size={16} className="spin" style={{ animation: 'spin 1s linear infinite' }} />
              Transcribing Hearing through Module 3 ASR (WAV)…
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
