import { useState, useEffect } from 'react';
import { useCase } from '../services/CaseContext';
import type { GeneralDocument } from '../types';
import {
  BookOpen,
  FileText,
  Search,
  Plus,
  Trash2,
  Edit3,
  Scale,
  FolderOpen,
  CheckCircle2,
  Tag,
  Copy,
  Check,
  Mic,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
} from 'lucide-react';

export default function Documents() {
  const {
    cases,
    activeCase,
    setActiveCaseId,
    generalDocs,
    addGeneralDoc,
    updateGeneralDoc,
    deleteGeneralDoc,
    removeFileFromCase,
    updateCaseFile,
  } = useCase();

  const [activeTab, setActiveTab] = useState<'case_files' | 'laws_library'>('case_files');
  const [selectedCaseId, setSelectedCaseId] = useState<string>(activeCase?.id || cases[0]?.id || '');
  const [searchQuery, setSearchQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');

  // Modal / Form state for General Document
  const [showDocModal, setShowDocModal] = useState(false);
  const [editingDocId, setEditingDocId] = useState<string | null>(null);
  const [modalTitle, setModalTitle] = useState('');
  const [modalCategory, setModalCategory] = useState<GeneralDocument['category']>('Statute / Bare Act');
  const [modalYear, setModalYear] = useState('');
  const [modalJurisdiction, setModalJurisdiction] = useState('India (Central)');
  const [modalSummary, setModalSummary] = useState('');
  const [modalFullText, setModalFullText] = useState('');
  const [modalCitations, setModalCitations] = useState('');

  // Editing Case File text modal & expansion state
  const [editingFileId, setEditingFileId] = useState<string | null>(null);
  const [editFileText, setEditFileText] = useState('');
  const [expandedFileIds, setExpandedFileIds] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (activeCase?.id) {
      setSelectedCaseId(activeCase.id);
    } else if (!cases.some((c) => c.id === selectedCaseId)) {
      setSelectedCaseId(cases[0]?.id || '');
    }
  }, [activeCase?.id, cases, selectedCaseId]);

  const currentCase = cases.find((c) => c.id === selectedCaseId) || activeCase || cases[0];

  const handleCopyText = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const openCreateModal = () => {
    setEditingDocId(null);
    setModalTitle('');
    setModalCategory('Statute / Bare Act');
    setModalYear('');
    setModalJurisdiction('India (Central)');
    setModalSummary('');
    setModalFullText('');
    setModalCitations('');
    setShowDocModal(true);
  };

  const openEditModal = (doc: GeneralDocument) => {
    setEditingDocId(doc.id);
    setModalTitle(doc.title);
    setModalCategory(doc.category);
    setModalYear(doc.actYear || '');
    setModalJurisdiction(doc.jurisdiction);
    setModalSummary(doc.summary);
    setModalFullText(doc.fullText);
    setModalCitations(doc.citations.join(', '));
    setShowDocModal(true);
  };

  const handleSaveDoc = (e: React.FormEvent) => {
    e.preventDefault();
    if (!modalTitle.trim()) return;

    const citationsArr = modalCitations
      .split(',')
      .map((c) => c.trim())
      .filter(Boolean);

    if (editingDocId) {
      updateGeneralDoc(editingDocId, {
        title: modalTitle.trim(),
        category: modalCategory,
        actYear: modalYear.trim() || undefined,
        jurisdiction: modalJurisdiction.trim(),
        summary: modalSummary.trim(),
        fullText: modalFullText.trim(),
        citations: citationsArr,
      });
    } else {
      addGeneralDoc({
        title: modalTitle.trim(),
        category: modalCategory,
        actYear: modalYear.trim() || undefined,
        jurisdiction: modalJurisdiction.trim(),
        summary: modalSummary.trim(),
        fullText: modalFullText.trim(),
        citations: citationsArr,
      });
    }

    setShowDocModal(false);
  };

  // Filtered general docs
  const filteredGeneralDocs = generalDocs.filter((d) => {
    const matchesSearch =
      d.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      d.summary.toLowerCase().includes(searchQuery.toLowerCase()) ||
      d.citations.some((c) => c.toLowerCase().includes(searchQuery.toLowerCase()));
    const matchesCat = categoryFilter === 'all' || d.category === categoryFilter;
    return matchesSearch && matchesCat;
  });

  return (
    <div style={{ maxWidth: 1200, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 4 }}>
            <div
              style={{
                width: 36,
                height: 36,
                borderRadius: 8,
                background: 'var(--primary-gradient)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <BookOpen size={20} color="#ffffff" />
            </div>
            <div>
              <h2 style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                Legal Documents & Bare Acts Library
              </h2>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Manage case-specific evidence and the statutory bare acts corpus powering citation grounding.
              </p>
            </div>
          </div>
        </div>

        {activeTab === 'laws_library' && (
          <button
            type="button"
            className="btn btn-primary"
            onClick={openCreateModal}
            style={{ display: 'flex', alignItems: 'center', gap: 8 }}
          >
            <Plus size={16} />
            <span>Add Statute / Bare Act</span>
          </button>
        )}
      </div>

      {/* Primary Tab Navigation */}
      <div style={{ display: 'flex', gap: 12, borderBottom: '1px solid var(--border)', paddingBottom: 2 }}>
        <button
          type="button"
          onClick={() => setActiveTab('case_files')}
          style={{
            padding: '10px 18px',
            fontSize: '0.9rem',
            fontWeight: 700,
            border: 'none',
            background: 'none',
            cursor: 'pointer',
            borderBottom: activeTab === 'case_files' ? '3px solid var(--accent)' : '3px solid transparent',
            color: activeTab === 'case_files' ? 'var(--accent)' : 'var(--text-muted)',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <FolderOpen size={16} />
          <span>Case Documents ({currentCase?.files.length || 0})</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('laws_library')}
          style={{
            padding: '10px 18px',
            fontSize: '0.9rem',
            fontWeight: 700,
            border: 'none',
            background: 'none',
            cursor: 'pointer',
            borderBottom: activeTab === 'laws_library' ? '3px solid var(--accent)' : '3px solid transparent',
            color: activeTab === 'laws_library' ? 'var(--accent)' : 'var(--text-muted)',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <Scale size={16} />
          <span>General Laws & Bare Acts ({generalDocs.length})</span>
        </button>
      </div>

      {/* ─── TAB 1: CASE-SPECIFIC EVIDENCE & DOCUMENTS ───────────────────────── */}
      {activeTab === 'case_files' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Case Selector Toolbar */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              background: '#ffffff',
              padding: '12px 16px',
              borderRadius: 'var(--radius)',
              border: '1px solid var(--border)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
                Select Matter:
              </span>
              <select
                className="input"
                style={{ width: 340, padding: '6px 10px', fontSize: '0.85rem' }}
                value={selectedCaseId}
                onChange={(e) => {
                  setSelectedCaseId(e.target.value);
                  setActiveCaseId(e.target.value);
                }}
              >
                {cases.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.caseNumber} — {c.title}
                  </option>
                ))}
              </select>
            </div>

            {currentCase && (
              <span className="badge badge-accent" style={{ fontSize: '0.74rem' }}>
                Court: {currentCase.court}
              </span>
            )}
          </div>

          {/* Files List */}
          {!currentCase || currentCase.files.length === 0 ? (
            <div
              className="card"
              style={{
                padding: 40,
                textAlign: 'center',
                color: 'var(--text-muted)',
                background: '#ffffff',
                border: '1px dashed var(--border)',
              }}
            >
              <FileText size={36} style={{ margin: '0 auto 12px', opacity: 0.5 }} />
              <h3 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
                No Documents Attached to this Matter
              </h3>
              <p style={{ fontSize: '0.82rem', maxWidth: 450, margin: '6px auto 16px' }}>
                You can upload pleadings, notices, or scanned memos in the <strong>Cases Matter</strong> tab.
              </p>
            </div>
          ) : (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(360px, 1fr))', gap: 16 }}>
              {currentCase.files.map((file) => {
                const hasText = Boolean(file.extractedText?.trim());
                const isExpanded = Boolean(expandedFileIds[file.id]);
                const trimmedText = file.extractedText?.trim() || '';

                return (
                <div
                  key={file.id}
                  className="card fade-in"
                  style={{
                    background: '#ffffff',
                    border: `1px solid ${hasText ? 'var(--border)' : '#fcd34d'}`,
                    borderRadius: 'var(--radius)',
                    padding: 18,
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                  }}
                >
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 10, gap: 8 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
                        <div
                          style={{
                            width: 34,
                            height: 34,
                            borderRadius: 'var(--radius-sm)',
                            background: file.type === 'audio' ? '#f3e8ff' : '#eff6ff',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            flexShrink: 0,
                          }}
                        >
                          {file.type === 'audio' ? (
                            <Mic size={18} color="#9333ea" />
                          ) : (
                            <FileText size={18} color="var(--accent)" />
                          )}
                        </div>
                        <div style={{ minWidth: 0 }}>
                          <h4
                            style={{
                              fontSize: '0.88rem',
                              fontWeight: 700,
                              color: 'var(--text-primary)',
                              wordBreak: 'break-all',
                            }}
                          >
                            {file.name}
                          </h4>
                          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                            {(file.size / 1024).toFixed(1)} KB • Uploaded {file.uploadedAt}
                          </span>
                        </div>
                      </div>

                      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 4, flexShrink: 0 }}>
                        <span className="badge badge-info" style={{ fontSize: '0.68rem', textTransform: 'uppercase' }}>
                          {file.type}
                        </span>
                        {hasText ? (
                          <span className="badge badge-success" style={{ fontSize: '0.62rem', display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                            <CheckCircle2 size={10} /> {trimmedText.length} chars
                          </span>
                        ) : (
                          <span className="badge badge-warning" style={{ fontSize: '0.62rem', display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                            <AlertTriangle size={10} /> No text
                          </span>
                        )}
                      </div>
                    </div>

                    {/* Extracted Text Preview / Full Viewer */}
                    <div
                      style={{
                        background: '#f8fafc',
                        border: '1px solid var(--border-light)',
                        borderRadius: 'var(--radius-sm)',
                        padding: '10px 12px',
                        fontSize: '0.78rem',
                        color: hasText ? 'var(--text-secondary)' : '#92400e',
                        maxHeight: isExpanded ? 460 : 120,
                        overflowY: 'auto',
                        fontFamily: 'monospace',
                        whiteSpace: 'pre-wrap',
                        marginBottom: 8,
                        lineHeight: 1.55,
                      }}
                    >
                      {hasText
                        ? file.extractedText
                        : file.type === 'audio'
                          ? '(No ASR transcript extracted)'
                          : '(No OCR/HTR text extracted)'}
                    </div>
                    {trimmedText.length > 180 && (
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedFileIds((prev) => ({ ...prev, [file.id]: !isExpanded }))
                        }
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 4,
                          background: 'none',
                          border: 'none',
                          color: 'var(--accent)',
                          fontSize: '0.74rem',
                          fontWeight: 700,
                          cursor: 'pointer',
                          padding: '0 0 10px',
                        }}
                      >
                        {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                        <span>{isExpanded ? 'Collapse Text' : 'Expand Full Text'}</span>
                      </button>
                    )}
                  </div>

                  {/* Actions */}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid var(--border-light)', paddingTop: 10 }}>
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary"
                      onClick={() => handleCopyText(file.extractedText || '', file.id)}
                      style={{ fontSize: '0.75rem', padding: '4px 8px' }}
                    >
                      {copiedId === file.id ? <Check size={13} color="green" /> : <Copy size={13} />}
                      <span>{copiedId === file.id ? 'Copied' : 'Copy Text'}</span>
                    </button>

                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        onClick={() => {
                          setEditingFileId(file.id);
                          setEditFileText(file.extractedText || '');
                        }}
                        style={{ fontSize: '0.75rem', padding: '4px 8px' }}
                      >
                        <Edit3 size={13} />
                        <span>Edit Text</span>
                      </button>

                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          if (currentCase && confirm(`Remove ${file.name} from this case?`)) {
                            removeFileFromCase(currentCase.id, file.id);
                          }
                        }}
                        style={{
                          fontSize: '0.75rem',
                          padding: '4px 8px',
                          color: 'var(--danger)',
                          background: '#fef2f2',
                          border: '1px solid #fecaca',
                        }}
                      >
                        <Trash2 size={13} />
                        <span>Delete</span>
                      </button>
                    </div>
                  </div>
                </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* ─── TAB 2: GENERAL LAWS & BARE ACTS CORPUS ──────────────────────────── */}
      {activeTab === 'laws_library' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Search & Category Filter Toolbar */}
          <div
            style={{
              display: 'flex',
              gap: 12,
              background: '#ffffff',
              padding: '12px 16px',
              borderRadius: 'var(--radius)',
              border: '1px solid var(--border)',
              alignItems: 'center',
              flexWrap: 'wrap',
            }}
          >
            <div style={{ flex: 1, minWidth: 260, position: 'relative' }}>
              <Search
                size={16}
                color="var(--text-muted)"
                style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)' }}
              />
              <input
                type="text"
                className="input"
                placeholder="Search statutes, bare acts, sections, keywords..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                style={{ paddingLeft: 36, width: '100%' }}
              />
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                Category:
              </span>
              <select
                className="input"
                value={categoryFilter}
                onChange={(e) => setCategoryFilter(e.target.value)}
                style={{ padding: '6px 12px', fontSize: '0.82rem' }}
              >
                <option value="all">All Categories ({generalDocs.length})</option>
                <option value="Statute / Bare Act">Statute / Bare Act</option>
                <option value="Code / Procedure">Code / Procedure</option>
                <option value="Precedent / Landmark Case">Precedent / Landmark Case</option>
                <option value="Regulation">Regulation</option>
              </select>
            </div>
          </div>

          {/* Grid of General Law Documents */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(380px, 1fr))', gap: 16 }}>
            {filteredGeneralDocs.map((doc) => (
              <div
                key={doc.id}
                className="card fade-in"
                style={{
                  background: '#ffffff',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius)',
                  padding: 20,
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  boxShadow: 'var(--shadow-sm)',
                }}
              >
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 10 }}>
                    <span className="badge badge-accent" style={{ fontSize: '0.7rem' }}>
                      {doc.category}
                    </span>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                      Updated: {doc.lastUpdated}
                    </span>
                  </div>

                  <h3
                    style={{
                      fontSize: '1rem',
                      fontWeight: 800,
                      color: 'var(--text-primary)',
                      lineHeight: 1.3,
                      marginBottom: 8,
                    }}
                  >
                    {doc.title}
                  </h3>

                  <p
                    style={{
                      fontSize: '0.82rem',
                      color: 'var(--text-secondary)',
                      lineHeight: 1.45,
                      marginBottom: 12,
                    }}
                  >
                    {doc.summary}
                  </p>

                  {/* Statutory Citations */}
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
                    {doc.citations.map((c, i) => (
                      <span key={i} className="badge badge-info" style={{ fontSize: '0.66rem' }}>
                        <Tag size={10} style={{ marginRight: 3 }} /> {c}
                      </span>
                    ))}
                  </div>

                  {/* Full Text Snippet */}
                  <div
                    style={{
                      background: '#f8fafc',
                      border: '1px solid var(--border-light)',
                      borderRadius: 'var(--radius-sm)',
                      padding: 12,
                      fontSize: '0.76rem',
                      color: 'var(--text-secondary)',
                      maxHeight: 140,
                      overflowY: 'auto',
                      whiteSpace: 'pre-wrap',
                      fontFamily: 'monospace',
                      marginBottom: 16,
                    }}
                  >
                    {doc.fullText}
                  </div>
                </div>

                {/* Footer Controls */}
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    borderTop: '1px solid var(--border-light)',
                    paddingTop: 12,
                  }}
                >
                  <button
                    type="button"
                    className="btn btn-sm btn-secondary"
                    onClick={() => handleCopyText(doc.fullText, doc.id)}
                    style={{ fontSize: '0.75rem', padding: '4px 8px' }}
                  >
                    {copiedId === doc.id ? <Check size={13} color="green" /> : <Copy size={13} />}
                    <span>{copiedId === doc.id ? 'Copied' : 'Copy Act Text'}</span>
                  </button>

                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary"
                      onClick={() => openEditModal(doc)}
                      style={{ fontSize: '0.75rem', padding: '4px 8px' }}
                    >
                      <Edit3 size={13} />
                      <span>Edit</span>
                    </button>

                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        if (confirm(`Delete '${doc.title}' from laws corpus?`)) {
                          deleteGeneralDoc(doc.id);
                        }
                      }}
                      style={{
                        fontSize: '0.75rem',
                        padding: '4px 8px',
                        color: 'var(--danger)',
                        background: '#fef2f2',
                        border: '1px solid #fecaca',
                      }}
                    >
                      <Trash2 size={13} />
                      <span>Delete</span>
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ─── MODAL: Add / Edit General Statute Document ──────────────────────── */}
      {showDocModal && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(15, 23, 42, 0.6)',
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
              background: '#ffffff',
              borderRadius: 'var(--radius)',
              maxWidth: 680,
              width: '100%',
              maxHeight: '90vh',
              overflowY: 'auto',
              padding: 24,
              boxShadow: 'var(--shadow-lg)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 18 }}>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                {editingDocId ? 'Edit Legal Statute / Bare Act' : 'Add New Statute to Bare Acts Corpus'}
              </h3>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setShowDocModal(false)}
              >
                ✕
              </button>
            </div>

            <form onSubmit={handleSaveDoc} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div>
                <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                  Statute Title / Act Name *
                </label>
                <input
                  type="text"
                  className="input"
                  required
                  placeholder="e.g. Specific Relief Act, 1963 — Section 14 & 20A"
                  value={modalTitle}
                  onChange={(e) => setModalTitle(e.target.value)}
                  style={{ width: '100%' }}
                />
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                <div>
                  <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                    Category
                  </label>
                  <select
                    className="input"
                    value={modalCategory}
                    onChange={(e) => setModalCategory(e.target.value as GeneralDocument['category'])}
                    style={{ width: '100%' }}
                  >
                    <option value="Statute / Bare Act">Statute / Bare Act</option>
                    <option value="Code / Procedure">Code / Procedure</option>
                    <option value="Precedent / Landmark Case">Precedent / Landmark Case</option>
                    <option value="Regulation">Regulation</option>
                  </select>
                </div>

                <div>
                  <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                    Enactment Year
                  </label>
                  <input
                    type="text"
                    className="input"
                    placeholder="e.g. 1963"
                    value={modalYear}
                    onChange={(e) => setModalYear(e.target.value)}
                    style={{ width: '100%' }}
                  />
                </div>
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                  Jurisdiction / Domain
                </label>
                <input
                  type="text"
                  className="input"
                  placeholder="e.g. India (Central Commercial)"
                  value={modalJurisdiction}
                  onChange={(e) => setModalJurisdiction(e.target.value)}
                  style={{ width: '100%' }}
                />
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                  Summary / Key Legal Effect
                </label>
                <input
                  type="text"
                  className="input"
                  placeholder="Brief synopsis of what this act or provision governs"
                  value={modalSummary}
                  onChange={(e) => setModalSummary(e.target.value)}
                  style={{ width: '100%' }}
                />
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                  Statutory Citations (comma-separated tags)
                </label>
                <input
                  type="text"
                  className="input"
                  placeholder="e.g. Section 14 SRA, Section 20A SRA, Specific Relief 1963"
                  value={modalCitations}
                  onChange={(e) => setModalCitations(e.target.value)}
                  style={{ width: '100%' }}
                />
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, marginBottom: 4 }}>
                  Full Bare Act Text / Statutory Language *
                </label>
                <textarea
                  className="input"
                  rows={8}
                  required
                  placeholder="Paste verbatim act text, sections, provisos, and explanations..."
                  value={modalFullText}
                  onChange={(e) => setModalFullText(e.target.value)}
                  style={{ width: '100%', fontFamily: 'monospace', fontSize: '0.8rem' }}
                />
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, marginTop: 10 }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowDocModal(false)}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary">
                  {editingDocId ? 'Save Changes' : 'Add Statute'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* ─── MODAL: Edit Case File Extracted Text ────────────────────────────── */}
      {editingFileId && currentCase && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(15, 23, 42, 0.6)',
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
              background: '#ffffff',
              borderRadius: 'var(--radius)',
              maxWidth: 600,
              width: '100%',
              padding: 24,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 800 }}>Edit Extracted Document Text</h3>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setEditingFileId(null)}
              >
                ✕
              </button>
            </div>

            <textarea
              className="input"
              rows={10}
              value={editFileText}
              onChange={(e) => setEditFileText(e.target.value)}
              style={{ width: '100%', fontFamily: 'monospace', fontSize: '0.82rem', marginBottom: 14 }}
            />

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setEditingFileId(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  updateCaseFile(currentCase.id, editingFileId, { extractedText: editFileText });
                  setEditingFileId(null);
                }}
              >
                Save Extracted Text
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
