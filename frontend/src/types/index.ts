// ─── Case Evidence / Attachment ───────────────────────────────────────────
export interface CaseFile {
  id: string;
  name: string;
  size: number;
  type: 'document' | 'handwriting' | 'audio';
  uploadedAt: string;
  extractedText?: string;
  ocrResult?: unknown;
  asrResult?: unknown;
  htrResult?: unknown;
}

// ─── Case Hearing Session ──────────────────────────────────────────────────
export interface CaseHearing {
  id: string;
  title: string;
  date: string;
  durationSeconds: number;
  transcript: string;
  intent?: string;
  segmentsCount?: number;
}

// ─── Case Types ────────────────────────────────────────────────────────────
export interface LegalCase {
  id: string;
  title: string;
  caseNumber: string;
  clientName: string;
  matterType: 'Litigation' | 'Corporate' | 'Property' | 'Criminal' | 'Arbitration';
  court: string;
  status: 'Active' | 'Under Review' | 'Closed';
  description: string;
  contextText: string;
  createdDate: string;
  citations: string[];
  files: CaseFile[];
  hearings: CaseHearing[];
}

// ─── General Legal Document / Bare Act / Law ──────────────────────────────
export interface GeneralDocument {
  id: string;
  title: string;
  category: 'Statute / Bare Act' | 'Code / Procedure' | 'Precedent / Landmark Case' | 'Regulation';
  actYear?: string;
  jurisdiction: string;
  summary: string;
  fullText: string;
  citations: string[];
  lastUpdated: string;
}

// ─── OCR Types ─────────────────────────────────────────────────────────────
export interface BoundingBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  page: number;
}

export interface OCRBlock {
  page: number;
  type: string;
  text: string;
  confidence: number;
  bbox?: BoundingBox;
  review_required: boolean;
  ocr_engine: string;
}

export interface DocumentMetadata {
  doc_type: string;
  parties: string[];
  date: string;
  jurisdiction: string;
}

export interface OCRResult {
  document_id: string;
  source: string;
  language: string;
  pages: number;
  full_text: string;
  blocks: OCRBlock[];
  metadata: DocumentMetadata;
  processing_time_s: number;
  low_confidence_pages: number[];
}

// ─── HTR Types ─────────────────────────────────────────────────────────────
export interface HTRRegion {
  page: number;
  type: string;
  text: string;
  confidence: number;
  bbox?: BoundingBox;
  review_required: boolean;
  htr_engine: string;
  language: string;
}

export interface HTRResult {
  document_id: string;
  source: string;
  input_type: string;
  language: string;
  regions: HTRRegion[];
  full_text: string;
  processing_time_s: number;
  low_confidence_regions: number;
}

// ─── ASR Types ─────────────────────────────────────────────────────────────
export interface ASRSegment {
  segment_id: number;
  start_s: number;
  end_s: number;
  text: string;
  confidence: number;
  no_speech_prob: number;
  review_required: boolean;
  asr_engine: string;
  language: string;
}

export interface ASRResult {
  document_id: string;
  source: string;
  language: string;
  language_probability: number;
  duration_s: number;
  transcript: string;
  segments: ASRSegment[];
  intent: string;
  processing_time_s: number;
  low_confidence_segments: number;
}

// ─── Fusion Types ──────────────────────────────────────────────────────────
export interface ReviewFlag {
  modality: string;
  text: string;
  reason: string;
}

export interface ModalityBlock {
  source: string;
  text: string;
  language: string;
  word_count: number;
  has_review_flags: boolean;
}

export interface FusedDocument {
  document_id: string;
  source_ids: string[];
  modalities: ModalityBlock[];
  fused_text: string;
  primary_language: string;
  detected_intent: string;
  review_flags: ReviewFlag[];
  total_word_count: number;
  processing_time_s: number;
}

// ─── RAG Types ─────────────────────────────────────────────────────────────
export interface Chunk {
  chunk_id: string;
  document_id: string;
  source_modality: string;
  text: string;
  chunk_index: number;
  start_char: number;
  end_char: number;
  has_review_flag: boolean;
  score: number | null;
}

export interface RetrievalResult {
  chunks: Chunk[];
  query: string;
  total_chunks_searched: number;
  retrieval_time_s: number;
}

// ─── LLM Types ─────────────────────────────────────────────────────────────
export interface Citation {
  chunk_id: string;
  document_id: string;
  source_modality: string;
  text_excerpt: string;
  relevance_score: number;
}

export interface LegalAnswer {
  answer_id: string;
  query: string;
  answer_text: string;
  citations: Citation[];
  confidence: number;
  language: string;
  detected_intent: string;
  processing_time_s: number;
  llm_engine: string;
  is_grounded: boolean;
  review_required: boolean;
}

// ─── Response Types ────────────────────────────────────────────────────────
export interface CitationBlock {
  index: number;
  source_modality: string;
  text_excerpt: string;
  chunk_id: string;
  relevance_score: number;
}

export interface FormattedResponse {
  response_id: string;
  query: string;
  answer: string;
  citations: CitationBlock[];
  format: string;
  language: string;
  confidence: number;
  is_grounded: boolean;
  review_required: boolean;
  processing_time_s: number;
}

// ─── Health Types ──────────────────────────────────────────────────────────
export interface HealthStatus {
  module: string;
  status: string;
  engines?: Record<string, { available: boolean; version?: string; optional?: boolean; note?: string }>;
  [key: string]: unknown;
}

// ─── Pipeline State ────────────────────────────────────────────────────────
export type PipelineStep =
  | 'idle'
  | 'uploading'
  | 'ocr'
  | 'htr'
  | 'asr'
  | 'fusion'
  | 'rag_ingest'
  | 'rag_query'
  | 'llm'
  | 'response'
  | 'done'
  | 'error';
