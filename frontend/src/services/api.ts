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

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8001';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120_000,
  validateStatus: (status) => status >= 200 && status < 600, // Do not throw on 503 so health checks return info
});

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
  const form = new FormData();
  form.append('file', file);
  const response = await api.post(
    `/api/v1/ocr/process?lang=${lang}&ocr_engine=${ocrEngine}&layout_engine=${layoutEngine}`,
    form,
    { headers: { 'Content-Type': 'multipart/form-data' } }
  );
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `OCR failed with status ${response.status}`);
  }
  return response.data;
}

// ─── HTR ───────────────────────────────────────────────────────────────────

export async function processHTR(
  file: File,
  lang = 'en',
  segmenter = 'heuristic',
  trocrVariant = 'base',
  spellcheck = true
): Promise<HTRResult> {
  const form = new FormData();
  form.append('file', file);
  const params = new URLSearchParams({
    lang,
    segmenter,
    trocr_variant: trocrVariant,
    spellcheck: String(spellcheck),
  });
  const response = await api.post(
    `/api/v1/htr/process?${params}`,
    form,
    { headers: { 'Content-Type': 'multipart/form-data' } }
  );
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `HTR failed with status ${response.status}`);
  }
  return response.data;
}

// ─── ASR ───────────────────────────────────────────────────────────────────

export async function processASR(
  file: File,
  lang = '',
  engine = 'whisper',
  modelSize = 'base'
): Promise<ASRResult> {
  const form = new FormData();
  form.append('file', file);
  const params = new URLSearchParams({ lang, engine, model_size: modelSize });
  const response = await api.post(
    `/api/v1/asr/process?${params}`,
    form,
    { headers: { 'Content-Type': 'multipart/form-data' } }
  );
  if (response.status >= 400) {
    throw new Error(response.data?.detail || `ASR failed with status ${response.status}`);
  }
  return response.data;
}

// ─── Fusion ────────────────────────────────────────────────────────────────

export async function fuseModalities(body: {
  ocr_result?: Record<string, unknown>;
  htr_result?: Record<string, unknown>;
  asr_result?: Record<string, unknown>;
  typed_text?: string;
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
  collection = 'legal_ai_default'
): Promise<{
  document_id: string;
  chunks_stored: number;
  chunk_ids: string[];
}> {
  const response = await api.post(`/api/v1/rag/ingest?collection=${encodeURIComponent(collection)}`, {
    ...fusedDoc,
    collection,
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
