import { useState, useEffect } from 'react';
import { useCase } from '../services/CaseContext';
import HearingRecorder from '../components/HearingRecorder';
import { processOCR, processHTR, processASR } from '../services/api';
import type { LegalCase, CaseFile } from '../types';
import {
  Plus,
  Trash2,
  CheckCircle2,
  FileText,
  Scale,
  Search,
  Upload,
  Mic,
  Clock,
  AlertTriangle,
  FolderOpen,
  ChevronDown,
  ChevronUp,
  Copy,
  Check,
  Edit3,
  X,
  Loader2,
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';

function makeUniqueId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}m ${secs.toString().padStart(2, '0')}s`;
}

async function extractCaseFile(
  file: File,
  useHtr: boolean
): Promise<{ caseFile: CaseFile; warning?: string }> {
  const isAudio =
    file.type.startsWith('audio/') ||
    /\.(wav|mp3|ogg|m4a|aac)$/i.test(file.name) ||
    (file.name.toLowerCase().endsWith('.webm') && !file.type.startsWith('video/'));
  const isPlainText = /\.(txt|md|csv|json)$/i.test(file.name);
  const isHtrSupported =
    file.type.includes('pdf') ||
    file.type.includes('image') ||
    /\.(pdf|png|jpg|jpeg|webp|tiff|tif|bmp)$/i.test(file.name);
  const isDocOrImage =
    isHtrSupported ||
    /\.(docx|doc|txt|md|csv|json)$/i.test(file.name);

  const uploadedAt = new Date().toISOString().split('T')[0];

  if (isAudio) {
    const asrResult = await processASR(file);
    const extractedText = asrResult.transcript?.trim() || '';
    let warning: string | undefined;
    if (!extractedText) {
      warning = `ASR finished for "${file.name}", but no speech transcript was detected. You can edit the text manually.`;
    } else if (asrResult.low_confidence_segments > 0) {
      warning = `ASR transcribed "${file.name}" with ${asrResult.low_confidence_segments} low-confidence segment(s) — please review.`;
    }
    return {
      caseFile: {
        id: makeUniqueId('file'),
        name: file.name,
        size: file.size,
        type: 'audio',
        uploadedAt,
        extractedText,
        asrResult,
      },
      warning,
    };
  }

  if (isDocOrImage) {
    if (useHtr && isHtrSupported) {
      try {
        const htrResult = await processHTR(file);
        const extractedText = htrResult.full_text?.trim() || '';
        let warning: string | undefined;
        if (!extractedText) {
          warning = `HTR finished for "${file.name}", but no handwritten text was recognized. You can edit the text manually.`;
        } else if (htrResult.low_confidence_regions > 0) {
          warning = `HTR extracted "${file.name}" with ${htrResult.low_confidence_regions} low-confidence region(s) — please review.`;
        }
        return {
          caseFile: {
            id: makeUniqueId('file'),
            name: file.name,
            size: file.size,
            type: 'handwriting',
            uploadedAt,
            extractedText,
            htrResult,
          },
          warning,
        };
      } catch (err: unknown) {
        const errMsg = err instanceof Error ? err.message : 'HTR processing failed';
        throw new Error(`HTR extraction failed for "${file.name}": ${errMsg}`);
      }
    }

    try {
      const ocrResult = await processOCR(file);
      const extractedText = ocrResult.full_text?.trim() || '';
      const warnings: string[] = [];
      if (useHtr && !isHtrSupported) {
        warnings.push(
          `HTR only supports handwritten images and PDFs; used standard document OCR for "${file.name}".`
        );
      }
      if (!extractedText) {
        warnings.push(
          `OCR finished for "${file.name}", but no readable text was extracted. You can edit the text manually.`
        );
      } else if (ocrResult.low_confidence_pages && ocrResult.low_confidence_pages.length > 0) {
        warnings.push(
          `OCR extracted "${file.name}" with low confidence on page(s) ${ocrResult.low_confidence_pages.join(', ')} — please review.`
        );
      }
      return {
        caseFile: {
          id: makeUniqueId('file'),
          name: file.name,
          size: file.size,
          type: 'document',
          uploadedAt,
          extractedText,
          ocrResult,
        },
        warning: warnings.length > 0 ? warnings.join(' ') : undefined,
      };
    } catch (err: unknown) {
      const errMsg = err instanceof Error ? err.message : 'OCR processing failed';
      if (isPlainText) {
        const directText = (await file.text()).trim();
        if (directText) {
          return {
            caseFile: {
              id: makeUniqueId('file'),
              name: file.name,
              size: file.size,
              type: 'document',
              uploadedAt,
              extractedText: directText,
            },
            warning: `Server OCR unavailable (${errMsg}); loaded plain text directly in browser for "${file.name}".`,
          };
        }
      }
      throw new Error(`OCR extraction failed for "${file.name}": ${errMsg}`);
    }
  }

  if (file.type.startsWith('text/')) {
    const directText = (await file.text()).trim();
    if (!directText) {
      return {
        caseFile: {
          id: makeUniqueId('file'),
          name: file.name,
          size: file.size,
          type: 'document',
          uploadedAt,
          extractedText: '',
        },
        warning: `"${file.name}" appears to be empty.`,
      };
    }
    return {
      caseFile: {
        id: makeUniqueId('file'),
        name: file.name,
        size: file.size,
        type: 'document',
        uploadedAt,
        extractedText: directText,
      },
    };
  }

  throw new Error(
    `Unsupported file type for "${file.name}". Upload PDF, image, DOCX, TXT, or audio files.`
  );
}

export default function Cases() {
  const {
    cases,
    activeCase,
    setActiveCaseId,
    createCase,
    deleteCase,
    addFileToCase,
    updateCaseFile,
    removeFileFromCase,
    addHearingToCase,
    removeHearingFromCase,
  } = useCase();
  const navigate = useNavigate();

  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCaseDetailId, setSelectedCaseDetailId] = useState<string | null>(
    activeCase?.id || cases[0]?.id || null
  );
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [showHearingModal, setShowHearingModal] = useState(false);

  // New Case Form
  const [newTitle, setNewTitle] = useState('');
  const [newCaseNumber, setNewCaseNumber] = useState('');
  const [newClient, setNewClient] = useState('');
  const [newCourt, setNewCourt] = useState('');
  const [newMatterType, setNewMatterType] = useState<LegalCase['matterType']>('Litigation');
  const [newDesc, setNewDesc] = useState('');
  const [newContext, setNewContext] = useState('');
  const [initialFiles, setInitialFiles] = useState<CaseFile[]>([]);
  const [useHtrForModal, setUseHtrForModal] = useState(false);
  const [isModalExtracting, setIsModalExtracting] = useState(false);
  const [modalExtractingName, setModalExtractingName] = useState<string | null>(null);
  const [modalExtractionError, setModalExtractionError] = useState<string | null>(null);
  const [modalExtractionWarning, setModalExtractionWarning] = useState<string | null>(null);
  const [expandedModalFileIds, setExpandedModalFileIds] = useState<Record<string, boolean>>({});

  // Dossier upload state
  const [useHtrForDossier, setUseHtrForDossier] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadingFileName, setUploadingFileName] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadWarning, setUploadWarning] = useState<string | null>(null);

  // File text viewer & editor state
  const [expandedFileIds, setExpandedFileIds] = useState<Record<string, boolean>>({});
  const [expandedHearingIds, setExpandedHearingIds] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingFile, setEditingFile] = useState<{ caseId: string; file: CaseFile } | null>(null);
  const [editFileText, setEditFileText] = useState('');

  // Keep selected case detail synchronized with activeCase
  useEffect(() => {
    if (activeCase?.id) {
      setSelectedCaseDetailId(activeCase.id);
    }
  }, [activeCase?.id]);

  const filteredCases = cases.filter(
    (c) =>
      c.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.caseNumber.toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.clientName.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const selectedCase = cases.find((c) => c.id === selectedCaseDetailId) || cases[0] || null;

  const resetCreateModal = () => {
    setNewTitle('');
    setNewCaseNumber('');
    setNewClient('');
    setNewCourt('');
    setNewMatterType('Litigation');
    setNewDesc('');
    setNewContext('');
    setInitialFiles([]);
    setUseHtrForModal(false);
    setModalExtractionError(null);
    setModalExtractionWarning(null);
    setExpandedModalFileIds({});
    setShowCreateModal(false);
  };

  const handleModalFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    if (!event.target.files || event.target.files.length === 0) return;
    const files = Array.from(event.target.files);
    setIsModalExtracting(true);
    setModalExtractionError(null);
    setModalExtractionWarning(null);

    const errors: string[] = [];
    const warnings: string[] = [];

    try {
      for (const file of files) {
        setModalExtractingName(file.name);
        try {
          const { caseFile, warning } = await extractCaseFile(file, useHtrForModal);
          setInitialFiles((prev) => [caseFile, ...prev]);
          setExpandedModalFileIds((prev) => ({ ...prev, [caseFile.id]: true }));
          if (warning) warnings.push(warning);
        } catch (err: unknown) {
          const msg = err instanceof Error ? err.message : `Extraction failed for ${file.name}`;
          errors.push(msg);
        }
      }
    } finally {
      setIsModalExtracting(false);
      setModalExtractingName(null);
      event.target.value = '';
    }

    if (errors.length > 0) {
      setModalExtractionError(errors.join(' | '));
    }
    if (warnings.length > 0) {
      setModalExtractionWarning(warnings.join(' | '));
    }
  };

  const handleCreateCase = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newCaseNumber.trim() || isModalExtracting) return;

    const created = createCase({
      title: newTitle.trim(),
      caseNumber: newCaseNumber.trim(),
      clientName: newClient.trim() || 'General Client',
      court: newCourt.trim() || 'High Court of Delhi',
      matterType: newMatterType,
      status: 'Active',
      description: newDesc.trim() || 'Legal matter proceeding.',
      contextText:
        newContext.trim() || `[CASE: ${newTitle.trim()}]\nDocket: ${newCaseNumber.trim()}`,
      citations: [],
      files: initialFiles,
    });

    setSelectedCaseDetailId(created.id);
    resetCreateModal();
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    if (!selectedCase || !event.target.files || event.target.files.length === 0) return;
    const targetCaseId = selectedCase.id;
    const files = Array.from(event.target.files);

    setIsUploading(true);
    setUploadError(null);
    setUploadWarning(null);

    const errors: string[] = [];
    const warnings: string[] = [];

    try {
      for (const file of files) {
        setUploadingFileName(file.name);
        try {
          const { caseFile, warning } = await extractCaseFile(file, useHtrForDossier);
          addFileToCase(targetCaseId, caseFile);
          setActiveCaseId(targetCaseId);
          setExpandedFileIds((prev) => ({ ...prev, [caseFile.id]: true }));
          if (warning) warnings.push(warning);
        } catch (err: unknown) {
          const msg = err instanceof Error ? err.message : `Extraction failed for ${file.name}`;
          errors.push(msg);
        }
      }
    } finally {
      setIsUploading(false);
      setUploadingFileName(null);
      event.target.value = '';
    }

    if (errors.length > 0) {
      setUploadError(errors.join(' | '));
    }
    if (warnings.length > 0) {
      setUploadWarning(warnings.join(' | '));
    }
  };

  const handleCopyText = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const openInChat = (caseId: string) => {
    setActiveCaseId(caseId);
    navigate('/');
  };

  return (
    <div>
      {/* Header */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: 20,
        }}
      >
        <div>
          <h2
            style={{
              fontSize: '1.4rem',
              fontWeight: 800,
              color: 'var(--text-primary)',
              letterSpacing: '-0.02em',
            }}
          >
            Cases & Matter Files
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginTop: 2 }}>
            Manage case briefs, attach legal evidence (PDFs/Images/Audio), and record live court hearings
          </p>
        </div>
        <button className="btn btn-primary" onClick={() => setShowCreateModal(true)}>
          <Plus size={16} /> New Case Matter
        </button>
      </div>

      {/* Main 2-Column Split: Case List on Left, Case Detail & Dossier on Right */}
      <div style={{ display: 'grid', gridTemplateColumns: '360px 1fr', gap: 24, alignItems: 'start' }}>
        {/* Left Column: Case Index */}
        <div>
          <div style={{ position: 'relative', marginBottom: 16 }}>
            <Search
              size={15}
              color="var(--text-muted)"
              style={{ position: 'absolute', left: 12, top: 11 }}
            />
            <input
              type="text"
              className="input"
              placeholder="Search docket or client…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{ paddingLeft: 34, fontSize: '0.82rem' }}
            />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {filteredCases.map((c) => {
              const isSelected = selectedCase?.id === c.id;
              const isActiveInChat = activeCase?.id === c.id;

              return (
                <div
                  key={c.id}
                  onClick={() => {
                    setSelectedCaseDetailId(c.id);
                    setActiveCaseId(c.id);
                    setUploadError(null);
                    setUploadWarning(null);
                    setShowHearingModal(false);
                  }}
                  style={{
                    padding: '14px 16px',
                    borderRadius: 'var(--radius)',
                    background: isSelected ? '#ffffff' : '#f8fafc',
                    border: `1px solid ${isSelected ? 'var(--accent)' : 'var(--border)'}`,
                    cursor: 'pointer',
                    boxShadow: isSelected ? 'var(--shadow-sm)' : 'none',
                    transition: 'var(--transition)',
                    borderLeft: isSelected ? '4px solid var(--accent)' : '1px solid var(--border)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <span className="badge badge-info" style={{ fontSize: '0.65rem' }}>
                      {c.matterType}
                    </span>
                    {isActiveInChat && (
                      <span className="badge badge-success" style={{ fontSize: '0.65rem' }}>
                        Active in Chat
                      </span>
                    )}
                  </div>

                  <h4
                    style={{
                      fontSize: '0.9rem',
                      fontWeight: 700,
                      color: 'var(--text-primary)',
                      marginBottom: 2,
                    }}
                  >
                    {c.title}
                  </h4>
                  <span
                    style={{
                      fontSize: '0.72rem',
                      fontFamily: 'monospace',
                      fontWeight: 600,
                      color: 'var(--accent)',
                      display: 'block',
                      marginBottom: 8,
                    }}
                  >
                    {c.caseNumber}
                  </span>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    <span>{c.files?.length || 0} Docs / Media</span>
                    <span>{c.hearings?.length || 0} Hearings</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right Column: Case Dossier & Attachments */}
        {selectedCase ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
            {/* Dossier Header Card */}
            <div className="card fade-in" style={{ padding: 22 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 14 }}>
                <div>
                  <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 6 }}>
                    <span className="badge badge-info">{selectedCase.matterType}</span>
                    <span className={`badge ${selectedCase.status === 'Active' ? 'badge-success' : 'badge-warning'}`}>
                      {selectedCase.status}
                    </span>
                    <span style={{ fontSize: '0.75rem', fontFamily: 'monospace', color: 'var(--accent)', fontWeight: 700 }}>
                      {selectedCase.caseNumber}
                    </span>
                  </div>
                  <h3 style={{ fontSize: '1.25rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                    {selectedCase.title}
                  </h3>
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: 2 }}>
                    Client: <strong>{selectedCase.clientName}</strong> · Forum: <strong>{selectedCase.court}</strong>
                  </p>
                </div>

                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    className="btn btn-primary btn-sm"
                    onClick={() => openInChat(selectedCase.id)}
                  >
                    <Scale size={14} /> Open in Chat
                  </button>
                  <button
                    className="btn btn-danger btn-sm"
                    onClick={() => deleteCase(selectedCase.id)}
                    title="Delete Case File"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              </div>

              <div
                style={{
                  background: '#f8fafc',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '12px 14px',
                  fontSize: '0.82rem',
                  lineHeight: 1.6,
                  color: 'var(--text-secondary)',
                }}
              >
                {selectedCase.description}
              </div>
            </div>

            {/* Evidence & Case Files Section */}
            <div className="card fade-in" style={{ padding: 22 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, gap: 12, flexWrap: 'wrap' }}>
                <div>
                  <h4 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                    Case Documents & Evidence Files ({selectedCase.files?.length || 0})
                  </h4>
                  <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    PDFs/Images undergo OCR (or HTR for handwriting); audio files are transcribed via ASR.
                  </p>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <label
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 5,
                      fontSize: '0.74rem',
                      color: 'var(--text-secondary)',
                      cursor: 'pointer',
                      margin: 0,
                      fontWeight: 600,
                    }}
                    title="Enable Handwriting Text Recognition (Module 2 HTR) for scanned handwritten notes"
                  >
                    <input
                      type="checkbox"
                      checked={useHtrForDossier}
                      onChange={(e) => setUseHtrForDossier(e.target.checked)}
                      disabled={isUploading}
                    />
                    Handwritten (HTR)
                  </label>

                  <label
                    htmlFor="case-file-upload"
                    className="btn btn-secondary btn-sm"
                    style={{ cursor: isUploading ? 'not-allowed' : 'pointer', margin: 0 }}
                  >
                    {isUploading ? (
                      <Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} />
                    ) : (
                      <Upload size={14} />
                    )}
                    {isUploading
                      ? `Extracting ${uploadingFileName ? uploadingFileName.slice(0, 18) : 'Text'}…`
                      : 'Attach File'}
                  </label>
                  <input
                    id="case-file-upload"
                    type="file"
                    multiple
                    style={{ display: 'none' }}
                    onChange={handleFileUpload}
                    disabled={isUploading}
                    accept=".pdf,.png,.jpg,.jpeg,.webp,.tiff,.bmp,.docx,.doc,.txt,.md,.csv,.json,.mp3,.wav,.m4a,.ogg,.webm"
                  />
                </div>
              </div>

              {(useHtrForDossier || isUploading) && (
                <div
                  style={{
                    background: '#eff6ff',
                    border: '1px solid #bfdbfe',
                    borderRadius: 'var(--radius-sm)',
                    padding: '8px 12px',
                    fontSize: '0.74rem',
                    color: '#1e40af',
                    marginBottom: 14,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6,
                  }}
                >
                  {isUploading && <Loader2 size={13} style={{ animation: 'spin 1s linear infinite', flexShrink: 0 }} />}
                  <span>
                    {isUploading && useHtrForDossier
                      ? `Running Handwriting Recognition (HTR) on "${uploadingFileName || 'document'}"… Initial TrOCR model loading on first run may take longer.`
                      : isUploading
                        ? `Extracting text from "${uploadingFileName || 'file'}"…`
                        : 'HTR mode enabled: supports handwritten images (PNG/JPG/TIFF/WebP/BMP) and single-page scanned PDFs. First-run model initialization may take longer.'}
                  </span>
                </div>
              )}

              {uploadError && (
                <div
                  style={{
                    background: 'var(--danger-soft)',
                    border: '1px solid var(--danger-border)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '10px 12px',
                    fontSize: '0.76rem',
                    color: 'var(--danger)',
                    marginBottom: 14,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                    <span>{uploadError}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setUploadError(null)}
                    style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'inherit' }}
                    aria-label="Dismiss error"
                  >
                    <X size={14} />
                  </button>
                </div>
              )}

              {uploadWarning && (
                <div
                  style={{
                    background: '#fffbeb',
                    border: '1px solid #fcd34d',
                    borderRadius: 'var(--radius-sm)',
                    padding: '10px 12px',
                    fontSize: '0.76rem',
                    color: '#92400e',
                    marginBottom: 14,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                    <span>{uploadWarning}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setUploadWarning(null)}
                    style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'inherit' }}
                    aria-label="Dismiss warning"
                  >
                    <X size={14} />
                  </button>
                </div>
              )}

              {selectedCase.files && selectedCase.files.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {selectedCase.files.map((file) => {
                    const hasText = Boolean(file.extractedText?.trim());
                    const isExpanded = Boolean(expandedFileIds[file.id]);
                    const trimmedText = file.extractedText?.trim() || '';

                    return (
                      <div
                        key={file.id}
                        style={{
                          padding: '12px 14px',
                          background: '#f8fafc',
                          border: `1px solid ${hasText ? 'var(--border)' : '#fcd34d'}`,
                          borderRadius: 'var(--radius-sm)',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: 1, minWidth: 0 }}>
                            <div
                              style={{
                                width: 34,
                                height: 34,
                                borderRadius: 6,
                                background: file.type === 'audio' ? '#f3e8ff' : '#e0e7ff',
                                color: file.type === 'audio' ? '#9333ea' : '#3730a3',
                                display: 'flex',
                                alignItems: 'center',
                                justifyContent: 'center',
                                flexShrink: 0,
                              }}
                            >
                              {file.type === 'audio' ? <Mic size={16} /> : <FileText size={16} />}
                            </div>
                            <div style={{ flex: 1, minWidth: 0 }}>
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                                <p
                                  style={{
                                    fontSize: '0.84rem',
                                    fontWeight: 700,
                                    color: 'var(--text-primary)',
                                    whiteSpace: 'nowrap',
                                    overflow: 'hidden',
                                    textOverflow: 'ellipsis',
                                    maxWidth: 320,
                                  }}
                                  title={file.name}
                                >
                                  {file.name}
                                </p>
                                <span className="badge badge-info" style={{ fontSize: '0.62rem', textTransform: 'uppercase' }}>
                                  {file.type}
                                </span>
                                {hasText ? (
                                  <span
                                    className="badge badge-success"
                                    style={{ fontSize: '0.62rem', display: 'inline-flex', alignItems: 'center', gap: 3 }}
                                  >
                                    <CheckCircle2 size={10} /> {trimmedText.length} chars
                                  </span>
                                ) : (
                                  <span
                                    className="badge badge-warning"
                                    style={{ fontSize: '0.62rem', display: 'inline-flex', alignItems: 'center', gap: 3 }}
                                  >
                                    <AlertTriangle size={10} /> No text extracted
                                  </span>
                                )}
                              </div>
                              {!isExpanded && (
                                <p
                                  style={{
                                    fontSize: '0.73rem',
                                    color: hasText ? 'var(--text-muted)' : '#92400e',
                                    whiteSpace: 'nowrap',
                                    overflow: 'hidden',
                                    textOverflow: 'ellipsis',
                                    marginTop: 3,
                                  }}
                                >
                                  {hasText
                                    ? trimmedText.slice(0, 140) + (trimmedText.length > 140 ? '…' : '')
                                    : 'No text extracted yet — click Edit Text to enter content manually.'}
                                </p>
                              )}
                            </div>
                          </div>

                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                            <button
                              type="button"
                              className="btn btn-sm btn-secondary"
                              onClick={() =>
                                setExpandedFileIds((prev) => ({ ...prev, [file.id]: !isExpanded }))
                              }
                              style={{ padding: '4px 8px', fontSize: '0.72rem' }}
                              title={isExpanded ? 'Collapse extracted text' : 'View extracted text'}
                            >
                              {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                              <span>{isExpanded ? 'Hide Text' : 'View Text'}</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-sm btn-secondary"
                              onClick={() => {
                                setEditingFile({ caseId: selectedCase.id, file });
                                setEditFileText(file.extractedText || '');
                              }}
                              style={{ padding: '4px 8px', fontSize: '0.72rem' }}
                              title="Edit extracted text"
                            >
                              <Edit3 size={12} />
                            </button>
                            <button
                              type="button"
                              className="btn btn-sm btn-danger"
                              onClick={() => removeFileFromCase(selectedCase.id, file.id)}
                              style={{ padding: '4px 8px' }}
                              title="Remove file"
                            >
                              <Trash2 size={12} />
                            </button>
                          </div>
                        </div>

                        {isExpanded && (
                          <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                              <span style={{ fontSize: '0.7rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                                Extracted {file.type === 'audio' ? 'ASR Transcript' : file.type === 'handwriting' ? 'HTR Text' : 'OCR Text'} · {(file.size / 1024).toFixed(1)} KB · Uploaded {file.uploadedAt}
                              </span>
                              {hasText && (
                                <button
                                  type="button"
                                  className="btn btn-sm btn-secondary"
                                  onClick={() => handleCopyText(trimmedText, file.id)}
                                  style={{ padding: '2px 8px', fontSize: '0.7rem' }}
                                >
                                  {copiedId === file.id ? <Check size={11} color="green" /> : <Copy size={11} />}
                                  <span>{copiedId === file.id ? 'Copied' : 'Copy'}</span>
                                </button>
                              )}
                            </div>
                            <div
                              style={{
                                background: '#ffffff',
                                border: '1px solid var(--border)',
                                borderRadius: 'var(--radius-sm)',
                                padding: '10px 12px',
                                fontSize: '0.78rem',
                                lineHeight: 1.55,
                                color: hasText ? 'var(--text-secondary)' : '#92400e',
                                fontFamily: 'monospace',
                                whiteSpace: 'pre-wrap',
                                maxHeight: 280,
                                overflowY: 'auto',
                              }}
                            >
                              {hasText
                                ? file.extractedText
                                : '(No text extracted from this file. Click the edit icon to enter or paste text manually.)'}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div
                  style={{
                    padding: '24px 16px',
                    textAlign: 'center',
                    background: '#f8fafc',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px dashed var(--border)',
                  }}
                >
                  <FolderOpen size={24} color="var(--text-muted)" style={{ margin: '0 auto 8px' }} />
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                    No files or documents attached yet. Click <strong>Attach File</strong> above to add legal pleadings, agreements, or memos.
                  </p>
                </div>
              )}
            </div>

            {/* Court Hearings Section */}
            <div className="card fade-in" style={{ padding: 22 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
                <div>
                  <h4 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                    Court Hearing Transcripts ({selectedCase.hearings?.length || 0})
                  </h4>
                  <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    Record live proceedings or arguments. Transcripts are indexed for RAG reasoning.
                  </p>
                </div>

                <button
                  className="btn btn-primary btn-sm"
                  onClick={() => setShowHearingModal(true)}
                >
                  <Mic size={14} /> Start Court Hearing
                </button>
              </div>

              {/* Hearing recorder overlay */}
              {showHearingModal && (
                <div style={{ marginBottom: 16 }}>
                  <HearingRecorder
                    caseId={selectedCase.id}
                    onHearingRecorded={(hearing, recordedCaseId) => {
                      const targetId = recordedCaseId || selectedCase.id;
                      addHearingToCase(targetId, hearing);
                      setActiveCaseId(targetId);
                      setShowHearingModal(false);
                    }}
                    onCancel={() => setShowHearingModal(false)}
                  />
                </div>
              )}

              {selectedCase.hearings && selectedCase.hearings.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  {selectedCase.hearings.map((h) => {
                    const isLong = h.transcript.length > 320;
                    const isExpanded = Boolean(expandedHearingIds[h.id]);

                    return (
                      <div
                        key={h.id}
                        style={{
                          padding: '14px 16px',
                          background: '#f8fafc',
                          border: '1px solid var(--border)',
                          borderRadius: 'var(--radius-sm)',
                          borderLeft: '3px solid var(--accent)',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                            <Mic size={15} color="var(--accent)" />
                            <h5 style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                              {h.title}
                            </h5>
                            <span className="badge badge-accent" style={{ fontSize: '0.65rem' }}>
                              {h.date}
                            </span>
                            <span
                              style={{
                                fontSize: '0.7rem',
                                color: 'var(--text-muted)',
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 3,
                              }}
                            >
                              <Clock size={11} /> {formatDuration(h.durationSeconds)}
                            </span>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                            <button
                              type="button"
                              className="btn btn-sm btn-secondary"
                              onClick={() => handleCopyText(h.transcript, h.id)}
                              style={{ padding: '3px 7px', fontSize: '0.7rem' }}
                              title="Copy transcript"
                            >
                              {copiedId === h.id ? <Check size={11} color="green" /> : <Copy size={11} />}
                            </button>
                            <button
                              type="button"
                              className="btn btn-sm btn-danger"
                              onClick={() => removeHearingFromCase(selectedCase.id, h.id)}
                              style={{ padding: '3px 6px' }}
                              title="Delete hearing"
                            >
                              <Trash2 size={12} />
                            </button>
                          </div>
                        </div>

                        <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.7, marginTop: 4, whiteSpace: 'pre-wrap' }}>
                          {isLong && !isExpanded ? `${h.transcript.slice(0, 320)}…` : h.transcript}
                        </p>
                        {isLong && (
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedHearingIds((prev) => ({ ...prev, [h.id]: !isExpanded }))
                            }
                            style={{
                              marginTop: 6,
                              background: 'none',
                              border: 'none',
                              color: 'var(--accent)',
                              fontSize: '0.74rem',
                              fontWeight: 700,
                              cursor: 'pointer',
                              padding: 0,
                            }}
                          >
                            {isExpanded ? 'Show less' : 'Read full transcript'}
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div
                  style={{
                    padding: '24px 16px',
                    textAlign: 'center',
                    background: '#f8fafc',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px dashed var(--border)',
                  }}
                >
                  <Mic size={24} color="var(--text-muted)" style={{ margin: '0 auto 8px' }} />
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                    No recorded court hearings for this matter. Click <strong>Start Court Hearing</strong> to capture and transcribe arguments live.
                  </p>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="card" style={{ textAlign: 'center', padding: 40 }}>
            <p style={{ color: 'var(--text-muted)' }}>Select or create a case matter to view docket files and records.</p>
          </div>
        )}
      </div>

      {/* Edit Case File Extracted Text Modal */}
      {editingFile && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(15, 23, 42, 0.5)',
            backdropFilter: 'blur(2px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 110,
            padding: 20,
          }}
        >
          <div
            className="card fade-in"
            style={{
              background: '#ffffff',
              borderRadius: 'var(--radius)',
              maxWidth: 620,
              width: '100%',
              padding: 24,
              boxShadow: 'var(--shadow-lg)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <h3 style={{ fontSize: '1.08rem', fontWeight: 800 }}>Edit Extracted Text</h3>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{editingFile.file.name}</p>
              </div>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setEditingFile(null)}
              >
                <X size={14} />
              </button>
            </div>

            <textarea
              className="textarea"
              rows={10}
              value={editFileText}
              onChange={(e) => setEditFileText(e.target.value)}
              style={{ width: '100%', fontFamily: 'monospace', fontSize: '0.8rem', marginBottom: 14 }}
              placeholder="Enter or correct the extracted text for this document..."
            />

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setEditingFile(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  updateCaseFile(editingFile.caseId, editingFile.file.id, {
                    extractedText: editFileText,
                  });
                  setEditingFile(null);
                }}
              >
                Save Extracted Text
              </button>
            </div>
          </div>
        </div>
      )}

      {/* New Case Creation Modal */}
      {showCreateModal && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(15, 23, 42, 0.45)',
            backdropFilter: 'blur(3px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
            padding: 20,
          }}
        >
          <div
            className="card fade-in"
            style={{
              width: '100%',
              maxWidth: 640,
              background: '#ffffff',
              boxShadow: 'var(--shadow-lg)',
              maxHeight: '90vh',
              overflowY: 'auto',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16 }}>
              <div>
                <h3 style={{ fontSize: '1.2rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: 4 }}>
                  Open New Case Matter
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Provide case details, baseline context text, and optionally attach initial documents or audio evidence.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={resetCreateModal}
                disabled={isModalExtracting}
                aria-label="Close modal"
              >
                <X size={14} />
              </button>
            </div>

            <form onSubmit={handleCreateCase} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div>
                <label>Matter / Case Title *</label>
                <input
                  type="text"
                  className="input"
                  required
                  placeholder="e.g. State Bank of India v. Global Enterprises"
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                />
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                <div>
                  <label>Docket / Case No *</label>
                  <input
                    type="text"
                    className="input"
                    required
                    placeholder="e.g. OMP (COMM) 184/2025"
                    value={newCaseNumber}
                    onChange={(e) => setNewCaseNumber(e.target.value)}
                  />
                </div>
                <div>
                  <label>Matter Type</label>
                  <select
                    className="select"
                    value={newMatterType}
                    onChange={(e) => setNewMatterType(e.target.value as LegalCase['matterType'])}
                  >
                    <option value="Litigation">Litigation</option>
                    <option value="Corporate">Corporate</option>
                    <option value="Property">Property</option>
                    <option value="Criminal">Criminal</option>
                    <option value="Arbitration">Arbitration</option>
                  </select>
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                <div>
                  <label>Client Name</label>
                  <input
                    type="text"
                    className="input"
                    placeholder="e.g. Alpha Infotech"
                    value={newClient}
                    onChange={(e) => setNewClient(e.target.value)}
                  />
                </div>
                <div>
                  <label>Court / Forum</label>
                  <input
                    type="text"
                    className="input"
                    placeholder="e.g. High Court of Delhi"
                    value={newCourt}
                    onChange={(e) => setNewCourt(e.target.value)}
                  />
                </div>
              </div>

              <div>
                <label>Matter Summary</label>
                <input
                  type="text"
                  className="input"
                  placeholder="Short description of dispute or claim"
                  value={newDesc}
                  onChange={(e) => setNewDesc(e.target.value)}
                />
              </div>

              <div>
                <label>Initial Case Context & Facts</label>
                <textarea
                  className="textarea"
                  rows={3}
                  placeholder="Enter initial pleadings, dispute timeline, statutes, or key facts…"
                  value={newContext}
                  onChange={(e) => setNewContext(e.target.value)}
                />
              </div>

              {/* Optional Initial Evidence Attachments */}
              <div
                style={{
                  background: '#f8fafc',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: 14,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 10 }}>
                  <div>
                    <label style={{ margin: 0, display: 'block' }}>
                      Initial Documents / Images / Audio (Optional)
                    </label>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                      Extracts text via OCR/HTR or ASR and attaches files directly to this case.
                    </span>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <label
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 4,
                        fontSize: '0.72rem',
                        color: 'var(--text-secondary)',
                        cursor: 'pointer',
                        margin: 0,
                        fontWeight: 600,
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={useHtrForModal}
                        onChange={(e) => setUseHtrForModal(e.target.checked)}
                        disabled={isModalExtracting}
                      />
                      Handwritten (HTR)
                    </label>

                    <label
                      htmlFor="modal-case-file-upload"
                      className="btn btn-secondary btn-sm"
                      style={{ cursor: isModalExtracting ? 'not-allowed' : 'pointer', margin: 0 }}
                    >
                      {isModalExtracting ? (
                        <Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} />
                      ) : (
                        <Upload size={14} />
                      )}
                      {isModalExtracting
                        ? `Extracting ${modalExtractingName ? modalExtractingName.slice(0, 16) : ''}…`
                        : 'Attach Files'}
                    </label>
                    <input
                      id="modal-case-file-upload"
                      type="file"
                      multiple
                      style={{ display: 'none' }}
                      onChange={handleModalFileUpload}
                      disabled={isModalExtracting}
                      accept=".pdf,.png,.jpg,.jpeg,.webp,.tiff,.bmp,.docx,.doc,.txt,.md,.csv,.json,.mp3,.wav,.m4a,.ogg,.webm"
                    />
                  </div>
                </div>

                {(useHtrForModal || isModalExtracting) && (
                  <div
                    style={{
                      background: '#eff6ff',
                      border: '1px solid #bfdbfe',
                      borderRadius: 'var(--radius-sm)',
                      padding: '8px 10px',
                      fontSize: '0.73rem',
                      color: '#1e40af',
                      marginBottom: 10,
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                    }}
                  >
                    {isModalExtracting && (
                      <Loader2 size={13} style={{ animation: 'spin 1s linear infinite', flexShrink: 0 }} />
                    )}
                    <span>
                      {isModalExtracting && useHtrForModal
                        ? `Running Handwriting Recognition (HTR) on "${modalExtractingName || 'document'}"… Initial TrOCR model loading on first run may take longer.`
                        : isModalExtracting
                          ? `Extracting text from "${modalExtractingName || 'file'}"…`
                          : 'HTR mode enabled: supports handwritten images (PNG/JPG/TIFF/WebP/BMP) and single-page scanned PDFs. First-run model initialization may take longer.'}
                    </span>
                  </div>
                )}

                {modalExtractionError && (
                  <div
                    style={{
                      background: 'var(--danger-soft)',
                      border: '1px solid var(--danger-border)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '8px 10px',
                      fontSize: '0.74rem',
                      color: 'var(--danger)',
                      marginBottom: 10,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <AlertTriangle size={13} style={{ flexShrink: 0 }} />
                      <span>{modalExtractionError}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setModalExtractionError(null)}
                      style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'inherit' }}
                      aria-label="Dismiss modal error"
                    >
                      <X size={13} />
                    </button>
                  </div>
                )}

                {modalExtractionWarning && (
                  <div
                    style={{
                      background: '#fffbeb',
                      border: '1px solid #fcd34d',
                      borderRadius: 'var(--radius-sm)',
                      padding: '8px 10px',
                      fontSize: '0.74rem',
                      color: '#92400e',
                      marginBottom: 10,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <AlertTriangle size={13} style={{ flexShrink: 0 }} />
                      <span>{modalExtractionWarning}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setModalExtractionWarning(null)}
                      style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'inherit' }}
                      aria-label="Dismiss modal warning"
                    >
                      <X size={13} />
                    </button>
                  </div>
                )}

                {initialFiles.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    {initialFiles.map((file) => {
                      const hasText = Boolean(file.extractedText?.trim());
                      const isExpanded = Boolean(expandedModalFileIds[file.id]);
                      return (
                        <div
                          key={file.id}
                          style={{
                            background: '#ffffff',
                            border: `1px solid ${hasText ? 'var(--border)' : '#fcd34d'}`,
                            borderRadius: 'var(--radius-sm)',
                            padding: '8px 10px',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, flex: 1 }}>
                              <span
                                style={{
                                  fontSize: '0.8rem',
                                  fontWeight: 700,
                                  color: 'var(--text-primary)',
                                  overflow: 'hidden',
                                  textOverflow: 'ellipsis',
                                  whiteSpace: 'nowrap',
                                }}
                              >
                                {file.name}
                              </span>
                              <span className="badge badge-info" style={{ fontSize: '0.6rem', textTransform: 'uppercase' }}>
                                {file.type}
                              </span>
                              <span
                                className={`badge ${hasText ? 'badge-success' : 'badge-warning'}`}
                                style={{ fontSize: '0.6rem' }}
                              >
                                {hasText ? `${file.extractedText!.trim().length} chars` : 'No text extracted'}
                              </span>
                            </div>

                            <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                              <button
                                type="button"
                                className="btn btn-sm btn-secondary"
                                onClick={() =>
                                  setExpandedModalFileIds((prev) => ({ ...prev, [file.id]: !isExpanded }))
                                }
                                style={{ padding: '2px 6px', fontSize: '0.68rem' }}
                              >
                                {isExpanded ? 'Hide' : 'Preview'}
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm btn-danger"
                                onClick={() =>
                                  setInitialFiles((prev) => prev.filter((f) => f.id !== file.id))
                                }
                                style={{ padding: '2px 6px' }}
                                title="Remove attachment"
                              >
                                <Trash2 size={11} />
                              </button>
                            </div>
                          </div>

                          {isExpanded && (
                            <div
                              style={{
                                marginTop: 8,
                                padding: '8px 10px',
                                background: '#f8fafc',
                                border: '1px solid var(--border-light)',
                                borderRadius: 'var(--radius-sm)',
                                fontSize: '0.74rem',
                                fontFamily: 'monospace',
                                whiteSpace: 'pre-wrap',
                                maxHeight: 130,
                                overflowY: 'auto',
                                color: hasText ? 'var(--text-secondary)' : '#92400e',
                              }}
                            >
                              {hasText ? file.extractedText : '(No text extracted from this file.)'}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div
                style={{
                  display: 'flex',
                  justifyContent: 'flex-end',
                  gap: 10,
                  marginTop: 6,
                  paddingTop: 12,
                  borderTop: '1px solid var(--border)',
                }}
              >
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={resetCreateModal}
                  disabled={isModalExtracting}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary" disabled={isModalExtracting}>
                  {isModalExtracting ? 'Extracting Files…' : `Create Case File${initialFiles.length > 0 ? ` (${initialFiles.length} attached)` : ''}`}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
