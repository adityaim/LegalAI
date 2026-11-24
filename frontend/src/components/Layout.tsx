import { NavLink, Outlet } from 'react-router-dom';
import {
  MessageSquare,
  Briefcase,
  BookOpen,
  GitBranch,
  LayoutDashboard,
  Scale,
  ShieldCheck,
} from 'lucide-react';
import { useCase } from '../services/CaseContext';

export default function Layout() {
  const { activeCase } = useCase();

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: 'var(--bg-primary)' }}>
      {/* Sidebar Navigation */}
      <aside
        style={{
          width: 260,
          background: 'var(--bg-secondary)',
          borderRight: '1px solid var(--border)',
          display: 'flex',
          flexDirection: 'column',
          position: 'fixed',
          top: 0,
          left: 0,
          bottom: 0,
          zIndex: 50,
          boxShadow: 'var(--shadow-xs)',
        }}
      >
        {/* Brand Header */}
        <div
          style={{
            padding: '24px 20px',
            borderBottom: '1px solid var(--border)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 8,
                background: 'var(--primary-gradient)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                boxShadow: '0 2px 8px rgba(15, 23, 42, 0.25)',
              }}
            >
              <Scale size={20} color="#ffffff" />
            </div>
            <div>
              <h1
                style={{
                  fontSize: '1.05rem',
                  fontWeight: 800,
                  color: 'var(--text-primary)',
                  letterSpacing: '-0.02em',
                  lineHeight: 1.2,
                }}
              >
                LEGAL AI
              </h1>
              <span
                style={{
                  fontSize: '0.68rem',
                  color: 'var(--text-muted)',
                  fontWeight: 600,
                  letterSpacing: '0.04em',
                  textTransform: 'uppercase',
                }}
              >
                Counsel Workspace
              </span>
            </div>
          </div>
        </div>

        {/* Primary Navigation */}
        <nav style={{ flex: 1, padding: '20px 14px', display: 'flex', flexDirection: 'column', gap: 4 }}>
          {/* Legal Chat */}
          <NavItem to="/" icon={<MessageSquare size={18} />} label="Legal Chat" badge="Grounded QA" />

          {/* Cases Matter */}
          <NavItem to="/cases" icon={<Briefcase size={18} />} label="Cases Matter" />

          {/* Documents & Laws Library */}
          <NavItem to="/documents" icon={<BookOpen size={18} />} label="Documents & Laws" badge="Library" />

          {/* Pipeline */}
          <NavItem to="/pipeline" icon={<GitBranch size={18} />} label="Pipeline" />

          {/* System Health */}
          <NavItem to="/dashboard" icon={<LayoutDashboard size={18} />} label="System Health" />
        </nav>

        {/* Active Case Context Pill in Sidebar */}
        {activeCase && (
          <div
            style={{
              margin: '0 14px 16px',
              padding: '12px 14px',
              background: '#f8fafc',
              border: '1px solid #e2e8f0',
              borderRadius: 'var(--radius)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
              <ShieldCheck size={14} color="var(--accent)" />
              <span
                style={{
                  fontSize: '0.7rem',
                  fontWeight: 700,
                  color: 'var(--accent)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                }}
              >
                Active Matter
              </span>
            </div>
            <p
              style={{
                fontSize: '0.8rem',
                fontWeight: 700,
                color: 'var(--text-primary)',
                whiteSpace: 'nowrap',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              }}
              title={activeCase.title}
            >
              {activeCase.title}
            </p>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
              {activeCase.caseNumber}
            </span>
          </div>
        )}

        {/* Footer */}
        <div
          style={{
            padding: '14px 20px',
            borderTop: '1px solid var(--border)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            background: '#ffffff',
          }}
        >
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 600 }}>
            LegalAI v0.7.0
          </span>
          <span className="badge badge-success" style={{ fontSize: '0.65rem' }}>
            System Online
          </span>
        </div>
      </aside>

      {/* Main Content Area */}
      <main
        style={{
          flex: 1,
          marginLeft: 260,
          padding: '32px 40px',
          minHeight: '100vh',
          background: 'var(--bg-primary)',
        }}
      >
        <Outlet />
      </main>
    </div>
  );
}

function NavItem({
  to,
  icon,
  label,
  badge,
}: {
  to: string;
  icon: React.ReactNode;
  label: string;
  badge?: string;
}) {
  return (
    <NavLink
      to={to}
      end={to === '/'}
      style={({ isActive }) => ({
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '10px 14px',
        borderRadius: 'var(--radius-sm)',
        textDecoration: 'none',
        fontSize: '0.86rem',
        fontWeight: isActive ? 700 : 500,
        color: isActive ? 'var(--accent)' : 'var(--text-secondary)',
        background: isActive ? 'var(--accent-soft)' : 'transparent',
        borderLeft: isActive ? '3px solid var(--accent)' : '3px solid transparent',
        transition: 'var(--transition)',
      })}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        {icon}
        <span>{label}</span>
      </div>
      {badge && (
        <span
          style={{
            fontSize: '0.62rem',
            fontWeight: 700,
            padding: '2px 6px',
            borderRadius: 4,
            background: '#e0e7ff',
            color: '#3730a3',
          }}
        >
          {badge}
        </span>
      )}
    </NavLink>
  );
}
