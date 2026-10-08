import React from 'react';

export default function EmbeddingsPage() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Embeddings Projection</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>Dimensionality reduction maps (t-SNE/UMAP projections) visualizing synthetic category vector clustering.</p>
      </div>

      <div className="glass-panel" style={{ minHeight: '400px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px', display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', textAlign: 'center', padding: '40px' }}>
        <div style={{ color: '#fbbc05', marginBottom: '16px' }}>
          <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 2L2 7l10 5 10-5-10-5z"></path>
            <path d="M2 17l10 5 10-5"></path>
            <path d="M2 12l10 5 10-5"></path>
          </svg>
        </div>
        <h2 style={{ fontSize: '20px', fontWeight: 500, color: '#202124', marginBottom: '8px' }}>t-SNE / UMAP Visualization</h2>
        <p style={{ color: '#5f6368', fontSize: '14px', maxWidth: '500px', marginBottom: '24px', lineHeight: '1.6' }}>
          No embeddings projection plots detected. Complete vector indexing setup to render embedding manifolds in multi-dimensional space.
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
          python -m scripts.build_index
        </code>
      </div>
    </div>
  );
}
