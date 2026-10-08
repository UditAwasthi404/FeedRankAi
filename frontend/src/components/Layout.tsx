import React, { ReactNode } from 'react';
import { NavLink } from 'react-router-dom';
import { 
  LayoutDashboard, 
  Settings2, 
  TrendingUp, 
  FolderGit2, 
  Rss, 
  Binary, 
  Archive,
  Cpu
} from 'lucide-react';

interface LayoutProps {
  children: ReactNode;
}

export default function Layout({ children }: LayoutProps) {
  const navItems = [
    { to: '/', label: 'Dashboard', icon: <LayoutDashboard size={20} /> },
    { to: '/simulation', label: 'Simulation', icon: <Settings2 size={20} /> },
    { to: '/training', label: 'Training Analytics', icon: <TrendingUp size={20} /> },
    { to: '/experiments', label: 'Experiments', icon: <FolderGit2 size={20} /> },
    { to: '/recommendations', label: 'Feed Viewer', icon: <Rss size={20} /> },
    { to: '/embeddings', label: 'Embeddings Projection', icon: <Binary size={20} /> },
    { to: '/registry', label: 'Model Registry', icon: <Archive size={20} /> },
  ];

  return (
    <div style={{ display: 'flex', minHeight: '100vh', backgroundColor: '#f8f9fa', color: '#202124' }}>
      {/* Sidebar Navigation */}
      <aside style={{ 
        width: '260px', 
        backgroundColor: '#ffffff', 
        borderRight: '1px solid #dadce0', 
        padding: '16px 8px', 
        display: 'flex', 
        flexDirection: 'column', 
        gap: '24px' 
      }}>
        {/* Brand Header */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', padding: '12px' }}>
          <div style={{ 
            backgroundColor: '#1a73e8', 
            padding: '8px', 
            borderRadius: '8px', 
            display: 'flex', 
            alignItems: 'center', 
            justifyContent: 'center',
            boxShadow: '0 1px 2px 0 rgba(60,64,67,0.3)'
          }}>
            <Cpu size={22} color="white" />
          </div>
          <span style={{ fontSize: '18px', fontWeight: 600, color: '#202124', fontFamily: 'var(--font-family)' }}>
            FeedRankAI
          </span>
        </div>

        {/* Navigation list in Google Style (pill-shaped selections) */}
        <nav style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              style={({ isActive }) => ({
                display: 'flex',
                alignItems: 'center',
                gap: '16px',
                padding: '10px 24px 10px 16px',
                borderRadius: '0 20px 20px 0',
                color: isActive ? '#1967d2' : '#5f6368',
                backgroundColor: isActive ? '#e8f0fe' : 'transparent',
                textDecoration: 'none',
                fontWeight: isActive ? 600 : 500,
                fontSize: '14px',
                marginRight: '8px',
                transition: 'all 0.15s ease-in-out'
              })}
            >
              {item.icon}
              <span>{item.label}</span>
            </NavLink>
          ))}
        </nav>
      </aside>

      {/* Main Content Pane */}
      <main style={{ flex: 1, padding: '40px', overflowY: 'auto', backgroundColor: '#f8f9fa' }}>
        {children}
      </main>
    </div>
  );
}
