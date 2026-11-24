import { useState, useRef, useEffect } from 'react';
import { Mic, Square, Loader2, AlertCircle, Radio } from 'lucide-react';
import { processASR } from '../services/api';
import { audioBufferToWav } from '../services/audioUtils';

interface AudioRecorderProps {
  onTranscriptReady: (transcript: string) => void;
  onLiveInterimText?: (interim: string) => void;
  disabled?: boolean;
}

// Window speech recognition typing
interface IWindow extends Window {
  webkitSpeechRecognition?: any;
  SpeechRecognition?: any;
}

export default function AudioRecorder({
  onTranscriptReady,
  onLiveInterimText,
  disabled = false,
}: AudioRecorderProps) {
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [liveStreamText, setLiveStreamText] = useState('');
  const [error, setError] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const speechRecognitionRef = useRef<any>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (speechRecognitionRef.current) {
        try {
          speechRecognitionRef.current.stop();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  const startRecording = async () => {
    setError(null);
    setLiveStreamText('');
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

      // ─── Setup Browser Real-Time Live Speech Recognition (for immediate visual feedback) ───
      const customWindow = window as unknown as IWindow;
      const SpeechRecognition = customWindow.SpeechRecognition || customWindow.webkitSpeechRecognition;

      if (SpeechRecognition) {
        try {
          const recognizer = new SpeechRecognition();
          speechRecognitionRef.current = recognizer;
          recognizer.continuous = true;
          recognizer.interimResults = true;
          recognizer.lang = 'en-IN'; // Optimized for Indian legal English

          recognizer.onresult = (event: any) => {
            let interimTranscript = '';
            let finalTranscript = '';

            for (let i = 0; i < event.results.length; ++i) {
              const res = event.results[i];
              if (res.isFinal) {
                finalTranscript += res[0].transcript + ' ';
              } else {
                interimTranscript += res[0].transcript;
              }
            }

            const currentLive = (finalTranscript + interimTranscript).trim();
            setLiveStreamText(currentLive);
            if (onLiveInterimText) {
              onLiveInterimText(currentLive);
            }
          };

          recognizer.onerror = () => {
            // Non-fatal, backend Whisper will still process full WAV
          };

          recognizer.start();
        } catch {
          // If browser speech recognition is not supported or errors, Whisper backend still executes
        }
      }

      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((track) => track.stop());

        // Stop live browser recognition
        if (speechRecognitionRef.current) {
          try {
            speechRecognitionRef.current.stop();
          } catch {
            // ignore
          }
          speechRecognitionRef.current = null;
        }

        const rawBlob = new Blob(audioChunksRef.current);
        setIsTranscribing(true);

        try {
          // Decode raw audio to AudioBuffer and encode as clean 16kHz WAV for libsndfile
          const audioCtx = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)({
            sampleRate: 16000,
          });
          const arrayBuf = await rawBlob.arrayBuffer();
          const audioBuffer = await audioCtx.decodeAudioData(arrayBuf);
          const wavBlob = audioBufferToWav(audioBuffer);
          await audioCtx.close();

          const audioFile = new File([wavBlob], `voice_${Date.now()}.wav`, {
            type: 'audio/wav',
          });

          // Transcribe through Module 3 ASR (Whisper)
          const asrResult = await processASR(audioFile);
          const finalWhisperTranscript = asrResult.transcript?.trim();

          if (finalWhisperTranscript) {
            onTranscriptReady(finalWhisperTranscript);
          } else if (liveStreamText.trim()) {
            // Fallback to live stream text if Whisper returned blank
            onTranscriptReady(liveStreamText.trim());
          } else {
            setError('No speech could be recognized. Please try speaking closer to your mic.');
          }
        } catch (err: unknown) {
          // If server ASR threw, fallback to the browser live stream transcript if available
          if (liveStreamText.trim()) {
            onTranscriptReady(liveStreamText.trim());
          } else {
            const msg = err instanceof Error ? err.message : 'ASR processing failed';
            setError(msg);
          }
        } finally {
          setIsTranscribing(false);
          setLiveStreamText('');
        }
      };

      mediaRecorder.start();
      setIsRecording(true);
      setRecordingSeconds(0);

      timerRef.current = window.setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Microphone permission denied';
      setError(`Microphone error: ${msg}`);
      setIsRecording(false);
    }
  };

  const stopRecording = () => {
    // Immediately stop speech recognition so it stops listening or waiting for silence
    if (speechRecognitionRef.current) {
      try {
        speechRecognitionRef.current.abort(); // immediately abort listening
      } catch {
        // ignore
      }
      speechRecognitionRef.current = null;
    }
    // Clear live interim text callback immediately
    if (onLiveInterimText) {
      onLiveInterimText('');
    }

    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
  };

  const formatTime = (secs: number) => {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}:${s < 10 ? '0' : ''}${s}`;
  };

  return (
    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
      {isRecording ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={stopRecording}
            style={{
              background: '#fee2e2',
              color: '#dc2626',
              border: '1px solid #f87171',
              fontWeight: 700,
            }}
            title="Click to conclude voice input"
          >
            <Square size={14} fill="#dc2626" />
            <span className="rec-pulse" style={{ display: 'inline-block', width: 8, height: 8, borderRadius: '50%', background: '#dc2626' }} />
            <span>Done ({formatTime(recordingSeconds)})</span>
          </button>

          <span
            style={{
              fontSize: '0.74rem',
              color: '#dc2626',
              fontWeight: 600,
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
            }}
          >
            <Radio size={13} className="spin" style={{ animation: 'spin 2s linear infinite' }} />
            Listening live…
          </span>
        </div>
      ) : isTranscribing ? (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          disabled
          style={{ color: 'var(--accent)', fontWeight: 600 }}
        >
          <Loader2 size={14} className="spin" style={{ animation: 'spin 1s linear infinite' }} />
          <span>Verifying ASR…</span>
        </button>
      ) : (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          onClick={startRecording}
          disabled={disabled}
          title="Speak your legal query with live real-time transcript"
          style={{ padding: '8px 12px' }}
        >
          <Mic size={16} color="var(--accent)" />
          <span>Voice</span>
        </button>
      )}

      {error && (
        <span
          style={{
            fontSize: '0.75rem',
            color: 'var(--danger)',
            display: 'inline-flex',
            alignItems: 'center',
            gap: 4,
          }}
        >
          <AlertCircle size={12} /> {error}
        </span>
      )}
    </div>
  );
}
