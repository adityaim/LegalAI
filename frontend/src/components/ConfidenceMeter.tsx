interface ConfidenceMeterProps {
  value: number;
  size?: 'sm' | 'md';
  showLabel?: boolean;
}

function getColor(value: number): string {
  if (value >= 80) return 'var(--success)';
  if (value >= 70) return 'var(--warning)';
  return 'var(--danger)';
}

export default function ConfidenceMeter({
  value,
  size = 'md',
  showLabel = true,
}: ConfidenceMeterProps) {
  const color = getColor(value);
  const height = size === 'sm' ? 4 : 6;

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
      <div
        style={{
          flex: 1,
          height,
          borderRadius: height / 2,
          background: 'var(--bg-secondary)',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            height: '100%',
            width: `${Math.min(100, Math.max(0, value))}%`,
            borderRadius: height / 2,
            background: color,
            transition: 'width 0.6s cubic-bezier(0.4, 0, 0.2, 1)',
          }}
        />
      </div>
      {showLabel && (
        <span
          style={{
            fontSize: size === 'sm' ? '0.7rem' : '0.8rem',
            fontWeight: 700,
            color,
            minWidth: 42,
            textAlign: 'right',
          }}
        >
          {value.toFixed(1)}%
        </span>
      )}
    </div>
  );
}
