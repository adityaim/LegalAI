import axios from 'axios';
import type {
  OCRResult,
  HTRResult,
  ASRResult,
  FusedDocument,
  RetrievalResult,
  LegalAnswer,
  FormattedResponse,
  HealthStatus,
} from '../types';

export const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8001';

const HEAVY_ML_TIMEOUT_MS = 600_000; // Allow first-time TrOCR/Whisper/OCR model load + CPU inference

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120_000,
  validateStatus: (status) => status >= 200 && status < 600, // Do not throw on 503 so health checks return info
});

/**
 * Upload a file to an ML extraction endpoint (OCR/HTR/ASR) with an extended timeout
 * and actionable timeout/network error reporting.
 */
async function postMultipartExtraction<T>(
  endpoint: string,
  file: File,
  label: 'OCR' | 'HTR' | 'ASR',
  timeoutMs = HEAVY_ML_TIMEOUT_MS
): Promise<T> {
  const form = new FormData();
  form.append('file', file);

  try {
    const response = await api.post<T>(endpoint, form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: timeoutMs,
    });
    if (response.status >= 400) {
      const detail = (response.data as { detail?: string } | undefined)?.detail;
      throw new Error(detail || `${label} failed with status ${response.status}`);
    }
    return response.data;
  } catch (err: unknown) {
    if (axios.isAxiosError(err)) {
      const isTimeout =
        err.code === 'ECONNABORTED' || err.message.toLowerCase().includes('timeout');
      if (isTimeout) {
        const timeoutSecs = Math.round(timeoutMs / 1000);
        throw new Error(
          `${label} timed out after ${timeoutSecs}s while processing "${file.name}". First-run model loading or large files on CPU may take longer — ensure the backend at ${API_BASE} is healthy and retry.`
        );
      }
      if (!err.response) {
        throw new Error(
          `${label} could not reach the backend at ${API_BASE} (${err.message}). Ensure the API server is running.`
        );
      }
      const detail = (err.response.data as { detail?: string } | undefined)?.detail;
      throw new Error(detail || `${label} failed: ${err.message}`);
    }
    throw err;
  }
}

// ─── Health Checks ─────────────────────────────────────────────────────────

export async function checkHealth(module: string): Promise<HealthStatus> {
  const { data } = await api.get(`/api/v1/${module}/health`);
  return data;
}

export async function checkAllHealth(): Promise<Record<string, HealthStatus>> {
  const modules = ['ocr', 'htr', 'asr', 'fusion', 'rag', 'llm', 'response'];
  const results: Record<string, HealthStatus> = {};

  const settled = await Promise.allSettled(
    modules.map((m) => checkHealth(m))
  );

  modules.forEach((m, i) => {
    const r = settled[i];
    if (r.status === 'fulfilled' && r.value) {
      results[m] = r.value;
    } else {
      results[m] = { module: m, status: 'unreachable' };
    }
  });

  return results;
}

// ─── OCR ───────────────────────────────────────────────────────────────────

export async function processOCR(
  file: File,
  lang = 'en',
  ocrEngine = 'paddle',
  layoutEngine = 'heuristic'
): Promise<OCRResult> {
  const params = new URLSearchParams({
    lang,
    ocr_engine: ocrEngine,
    layout_engine: layoutEngine,
  });
  return postMultipartExtraction<OCRResult>(`/api/v1/ocr/process?${params}`, file, 'OCR');
}

// ─── HTR ───────────────────────────────────────────────────────────────────

export async function processHTR(
  file: File,
  lang = 'en',
  segmenter = 'heuristic',
  trocrVariant = 'base',
  spellcheck = true
): Promise<HTRResult> {
  const params = new URLSearchParams({
    lang,
    segmenter,
    trocr_variant: trocrVariant,
    spellcheck: String(spellcheck),
  });
  return postMultipartExtraction<HTRResult>(`/api/v1/htr/process?${params}`, file, 'HTR');
}

// ─── ASR ───────────────────────────────────────────────────────────────────

export async function processASR(
  file: File,
  lang = '',
  engine = 'whisper',
  modelSize = 'base'
): Promise<ASRResult> {
  const params = new URLSearchParams({ lang, engine, model_size: modelSize });
  return postMultipartExtraction<ASRResult>(`/api/v1/asr/process?${params}`, file, 'ASR');
}

// ─── Fusion ────────────────────────────────────────────────────────────────

export async function fuseModalities(body: {
  ocr_result?: Record<string, unknown>;
  htr_result?: Record<string, unknown>;
  asr_result?: Record<string, unknown>;
  typed_text?: string;
  enable_deduplication?: boolean;
  min_block_chars?: number;
}): Promise<FusedDocument> {
  const response = await api.post('/api/v1/fusion/fuse', body);
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `Fusion failed with status ${response.status}`);
  }
  return response.data;
}

// ─── RAG ───────────────────────────────────────────────────────────────────

export async function ragIngest(
  fusedDoc: Record<string, unknown>,
  collection = 'legal_ai_default',
  replaceCollection = false
): Promise<{
  document_id: string;
  collection?: string;
  chunks_stored: number;
  chunk_ids: string[];
}> {
  const params = new URLSearchParams({
    collection,
    replace_collection: String(replaceCollection),
  });
  const response = await api.post(`/api/v1/rag/ingest?${params}`, {
    ...fusedDoc,
    collection,
    replace_collection: replaceCollection,
  });
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `RAG ingest failed with status ${response.status}`);
  }
  return response.data;
}

export async function ragQuery(
  query: string,
  topK = 5,
  collection = 'legal_ai_default',
  useMmr = true,
  mmrLambda = 0.5,
  minScore = 0.0
): Promise<RetrievalResult> {
  const response = await api.post('/api/v1/rag/query', {
    query,
    top_k: topK,
    collection,
    use_mmr: useMmr,
    mmr_lambda: mmrLambda,
    min_score: minScore,
  });
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `RAG query failed with status ${response.status}`);
  }
  return response.data;
}

// ─── LLM ───────────────────────────────────────────────────────────────────

export async function llmReason(body: {
  query: string;
  fused_document_text?: string;
  retrieval_context?: string;
  language?: string;
  detected_intent?: string;
  max_tokens?: number;
}): Promise<LegalAnswer> {
  const response = await api.post('/api/v1/llm/reason', body);
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `LLM reasoning failed with status ${response.status}`);
  }
  return response.data;
}

// ─── Response ──────────────────────────────────────────────────────────────

export async function formatResponse(
  legalAnswer: Record<string, unknown>,
  format = 'markdown'
): Promise<FormattedResponse> {
  const response = await api.post('/api/v1/response/format', {
    ...legalAnswer,
    format,
  });
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `Formatting failed with status ${response.status}`);
  }
  return response.data;
}
