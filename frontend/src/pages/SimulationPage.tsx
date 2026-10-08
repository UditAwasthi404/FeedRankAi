import React from 'react';

export default function SimulationPage() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Simulation Analytics</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>Session scrolls event tracking, user activity distribution, and category density histograms.</p>
      </div>

      <div className="glass-panel" style={{ minHeight: '400px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px', display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', textAlign: 'center', padding: '40px' }}>
        <div style={{ color: '#ea4335', marginBottom: '16px' }}>
          <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
            <line x1="9" y1="3" x2="9" y2="21"></line>
            <line x1="15" y1="3" x2="15" y2="21"></line>
            <line x1="3" y1="9" x2="21" y2="9"></line>
            <line x1="3" y1="15" x2="21" y2="15"></line>
          </svg>
        </div>
        <h2 style={{ fontSize: '20px', fontWeight: 500, color: '#202124', marginBottom: '8px' }}>Dataset & Interaction Profiles</h2>
        <p style={{ color: '#5f6368', fontSize: '14px', maxWidth: '500px', marginBottom: '24px', lineHeight: '1.6' }}>
          No active simulation logs detected. Trigger simulation scripts locally to generate user interaction behavior and categories.
        </p>
        <code style={{ 
          fontFamily: 'monospace', 
          backgroundColor: '#f1f3f4', 
          color: '#202124', 
          padding: '8px 16px', 
          borderRadius: '4px',
          border: '1px solid #dadce0',
          fontSize: '13px'
        }}>
          python -m scripts.generate_data
        </code>
      </div>
    </div>
  );
}
