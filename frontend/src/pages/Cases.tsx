import { useState } from 'react';
import { useCase } from '../services/CaseContext';
import HearingRecorder from '../components/HearingRecorder';
import { processOCR, processASR } from '../services/api';
import type { LegalCase, CaseFile, CaseHearing } from '../types';
import {
  Briefcase,
  Plus,
  Trash2,
  CheckCircle2,
  FileText,
  Building,
  Scale,
  Calendar,
  Search,
  Upload,
  Mic,
  Clock,
  ChevronRight,
  Eye,
  FileCode,
  AlertTriangle,
  FolderOpen,
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';

export default function Cases() {
  const {
    cases,
    activeCase,
    setActiveCaseId,
    createCase,
    deleteCase,
    addFileToCase,
    removeFileFromCase,
    addHearingToCase,
    removeHearingFromCase,
  } = useCase();
  const navigate = useNavigate();

  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCaseDetailId, setSelectedCaseDetailId] = useState<string | null>(cases[0]?.id || null);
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

  // Upload state
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const filteredCases = cases.filter(
    (c) =>
      c.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.caseNumber.toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.clientName.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const selectedCase = cases.find((c) => c.id === selectedCaseDetailId) || cases[0] || null;

  const handleCreateCase = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newCaseNumber.trim()) return;

    const created = createCase({
      title: newTitle.trim(),
      caseNumber: newCaseNumber.trim(),
      clientName: newClient.trim() || 'General Client',
      court: newCourt.trim() || 'High Court of Delhi',
      matterType: newMatterType,
      status: 'Active',
      description: newDesc.trim() || 'Legal matter proceeding.',
      contextText: newContext.trim() || `[CASE: ${newTitle.trim()}]\nDocket: ${newCaseNumber.trim()}`,
      citations: [],
    });

    setSelectedCaseDetailId(created.id);
    setNewTitle('');
    setNewCaseNumber('');
    setNewClient('');
    setNewCourt('');
    setNewDesc('');
    setNewContext('');
    setShowCreateModal(false);
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    if (!selectedCase || !event.target.files || event.target.files.length === 0) return;
    const file = event.target.files[0];
    setIsUploading(true);
    setUploadError(null);

    try {
      let extractedText = '';
      const isAudio = file.type.includes('audio') || /\.(wav|mp3|ogg|m4a|aac)$/i.test(file.name);
      const isDocOrImage = file.type.includes('pdf') || file.type.includes('image') ||
        /\.(pdf|png|jpg|jpeg|webp|tiff|bmp|docx|doc|txt|md|csv|json)$/i.test(file.name);

      if (isAudio) {
        try {
          const asrResult = await processASR(file);
          extractedText = asrResult.transcript || 'Audio transcription completed.';
        } catch {
          extractedText = `Audio recording attached: ${file.name}`;
        }
      } else if (isDocOrImage) {
        try {
          const ocrResult = await processOCR(file);
          extractedText = ocrResult.full_text || `Document processed: ${file.name}`;
        } catch (err: unknown) {
          // If server OCR fails for plain text/md/csv, read directly in browser as fallback
          if (/\.(txt|md|csv|json)$/i.test(file.name)) {
            try {
              extractedText = await file.text();
            } catch {
              extractedText = `Document attached: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
            }
          } else {
            extractedText = `Document attached: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
          }
        }
      } else {
        // Fallback text reader
        try {
          extractedText = await file.text();
        } catch {
          extractedText = `File attached: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        }
      }

      const caseFile: CaseFile = {
        id: `file-${Date.now()}`,
        name: file.name,
        size: file.size,
        type: isAudio ? 'audio' : 'document',
        uploadedAt: new Date().toISOString().split('T')[0],
        extractedText,
      };

      addFileToCase(selectedCase.id, caseFile);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Upload failed';
      setUploadError(msg);
    } finally {
      setIsUploading(false);
      event.target.value = '';
    }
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
                  onClick={() => setSelectedCaseDetailId(c.id)}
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
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
                <div>
                  <h4 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                    Case Documents & Evidence Files ({selectedCase.files?.length || 0})
                  </h4>
                  <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    Uploaded PDFs/Images undergo OCR processing; audio files are transcribed via ASR.
                  </p>
                </div>

                <div>
                  <label
                    htmlFor="case-file-upload"
                    className="btn btn-secondary btn-sm"
                    style={{ cursor: isUploading ? 'not-allowed' : 'pointer', margin: 0 }}
                  >
                    <Upload size={14} /> {isUploading ? 'Extracting Text…' : 'Attach File'}
                  </label>
                  <input
                    id="case-file-upload"
                    type="file"
                    style={{ display: 'none' }}
                    onChange={handleFileUpload}
                    disabled={isUploading}
                    accept=".pdf,.png,.jpg,.jpeg,.mp3,.wav,.m4a"
                  />
                </div>
              </div>

              {uploadError && (
                <div
                  style={{
                    background: 'var(--danger-soft)',
                    border: '1px solid var(--danger-border)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '8px 12px',
                    fontSize: '0.75rem',
                    color: 'var(--danger)',
                    marginBottom: 14,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6,
                  }}
                >
                  <AlertTriangle size={14} /> {uploadError}
                </div>
              )}

              {selectedCase.files && selectedCase.files.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {selectedCase.files.map((file) => (
                    <div
                      key={file.id}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        padding: '12px 14px',
                        background: '#f8fafc',
                        border: '1px solid var(--border)',
                        borderRadius: 'var(--radius-sm)',
                      }}
                    >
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
                          <p
                            style={{
                              fontSize: '0.84rem',
                              fontWeight: 700,
                              color: 'var(--text-primary)',
                              whiteSpace: 'nowrap',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                            }}
                          >
                            {file.name}
                          </p>
                          <p
                            style={{
                              fontSize: '0.72rem',
                              color: 'var(--text-muted)',
                              whiteSpace: 'nowrap',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              marginTop: 2,
                            }}
                          >
                            {file.extractedText ? file.extractedText.slice(0, 90) + '…' : 'Processing complete'}
                          </p>
                        </div>
                      </div>

                      <button
                        className="btn btn-sm btn-danger"
                        onClick={() => removeFileFromCase(selectedCase.id, file.id)}
                        style={{ padding: '4px 8px', marginLeft: 12 }}
                        title="Remove file"
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  ))}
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
                    onHearingRecorded={(hearing) => {
                      addHearingToCase(selectedCase.id, hearing);
                      setShowHearingModal(false);
                    }}
                    onCancel={() => setShowHearingModal(false)}
                  />
                </div>
              )}

              {selectedCase.hearings && selectedCase.hearings.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  {selectedCase.hearings.map((h) => (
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
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <Mic size={15} color="var(--accent)" />
                          <h5 style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                            {h.title}
                          </h5>
                          <span className="badge badge-accent" style={{ fontSize: '0.65rem' }}>
                            {h.date}
                          </span>
                        </div>
                        <button
                          className="btn btn-sm btn-danger"
                          onClick={() => removeHearingFromCase(selectedCase.id, h.id)}
                          style={{ padding: '3px 6px' }}
                          title="Delete hearing"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>

                      <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.7, marginTop: 4 }}>
                        {h.transcript}
                      </p>
                    </div>
                  ))}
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
              maxWidth: 580,
              background: '#ffffff',
              boxShadow: 'var(--shadow-lg)',
              maxHeight: '90vh',
              overflowY: 'auto',
            }}
          >
            <h3 style={{ fontSize: '1.2rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: 4 }}>
              Open New Case Matter
            </h3>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 20 }}>
              Provide case details and baseline context text to ground RAG reasoning.
            </p>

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

              <div
                style={{
                  display: 'flex',
                  justifyContent: 'flex-end',
                  gap: 10,
                  marginTop: 10,
                  paddingTop: 12,
                  borderTop: '1px solid var(--border)',
                }}
              >
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowCreateModal(false)}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary">
                  Create Case File
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
