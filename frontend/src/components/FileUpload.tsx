import { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { Upload, FileText, Mic, Image } from 'lucide-react';

interface FileUploadProps {
  onFileSelect: (file: File) => void;
  accept: Record<string, string[]>;
  label: string;
  description: string;
  icon?: 'document' | 'audio' | 'image';
  disabled?: boolean;
}

const iconMap = {
  document: FileText,
  audio: Mic,
  image: Image,
};

export default function FileUpload({
  onFileSelect,
  accept,
  label,
  description,
  icon = 'document',
  disabled = false,
}: FileUploadProps) {
  const onDrop = useCallback(
    (accepted: File[]) => {
      if (accepted.length > 0) {
        onFileSelect(accepted[0]);
      }
    },
    [onFileSelect]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept,
    maxFiles: 1,
    disabled,
  });

  const Icon = iconMap[icon];

  return (
    <div
      {...getRootProps()}
      style={{
        border: `2px dashed ${isDragActive ? 'var(--accent)' : 'var(--border)'}`,
        borderRadius: 'var(--radius)',
        padding: '40px 24px',
        textAlign: 'center',
        cursor: disabled ? 'not-allowed' : 'pointer',
        transition: 'var(--transition)',
        background: isDragActive ? 'var(--accent-soft)' : 'transparent',
        opacity: disabled ? 0.5 : 1,
      }}
    >
      <input {...getInputProps()} />
      <div
        style={{
          width: 48,
          height: 48,
          borderRadius: 12,
          background: 'var(--accent-soft)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          margin: '0 auto 16px',
        }}
      >
        {isDragActive ? (
          <Upload size={24} color="var(--accent)" />
        ) : (
          <Icon size={24} color="var(--accent)" />
        )}
      </div>
      <p style={{ fontWeight: 600, marginBottom: 4 }}>{label}</p>
      <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
        {isDragActive ? 'Drop the file here…' : description}
      </p>
    </div>
  );
}
