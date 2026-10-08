import React, { useEffect, useState } from 'react';

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

interface Experiment {
  experiment_id: string;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

function fmt(val: unknown): string {
  if (val === undefined || val === null) return '—';
  if (typeof val === 'number') return val % 1 === 0 ? String(val) : val.toFixed(4);
  if (typeof val === 'object') return JSON.stringify(val);
  return String(val);
}

const METRIC_COLORS: Record<string, string> = {
  ndcg: '#1a73e8',
  precision: '#34a853',
  recall: '#fbbc05',
  mrr: '#1a73e8',
  rmse: '#ea4335',
  training_time_s: '#5f6368',
};

function getColor(key: string): string {
  for (const [k, c] of Object.entries(METRIC_COLORS)) {
    if (key.toLowerCase().includes(k)) return c;
  }
  return '#5f6368';
}

export default function ExperimentsPage() {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API}/experiments`)
      .then((r) => r.json())
      .then((data: Experiment[]) => {
        setExperiments(data);
        if (data.length > 0) setSelected(data[data.length - 1].experiment_id);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  const selectedExp = experiments.find((e) => e.experiment_id === selected);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Experiments Workspace</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>
          {loading ? 'Loading…' : `${experiments.length} tracked runs — click any to inspect full metrics and config snapshot.`}
        </p>
      </div>

      {loading ? (
        <div className="glass-panel" style={{ backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
          <p style={{ color: '#5f6368' }}>Fetching experiments from API…</p>
        </div>
      ) : experiments.length === 0 ? (
        <div className="glass-panel" style={{ minHeight: '300px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px', display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center' }}>
          <p style={{ color: '#5f6368', marginBottom: '12px' }}>
            No experiments found. Run a training script to populate runs:
          </p>
          <code style={{ display: 'block', backgroundColor: '#f1f3f4', border: '1px solid #dadce0', color: '#1a73e8', padding: '8px 16px', borderRadius: '4px', fontSize: '13px' }}>
            python -m scripts.train --model-type xgboost
          </code>
        </div>
      ) : (
        <div style={{ display: 'grid', gridTemplateColumns: '260px 1fr', gap: '24px', alignItems: 'start' }}>

          {/* Sidebar list */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {[...experiments].reverse().map((exp) => {
              const modelName = String((exp.config as Record<string, string>)?.experiment_name ?? exp.experiment_id);
              const hasMetrics = Object.keys(exp.metrics).length > 0;
              const isActive = selected === exp.experiment_id;
              return (
                <div
                  key={exp.experiment_id}
                  onClick={() => setSelected(exp.experiment_id)}
                  style={{
                    padding: '12px 16px', borderRadius: '6px', cursor: 'pointer',
                    border: `1px solid ${isActive ? '#1a73e8' : '#dadce0'}`,
                    backgroundColor: isActive ? '#e8f0fe' : '#ffffff',
                    transition: 'all 0.15s',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div>
                      <p style={{ fontSize: '13px', fontWeight: 600, color: isActive ? '#1967d2' : '#202124' }}>{exp.experiment_id}</p>
                      <p style={{ fontSize: '11px', color: '#5f6368', marginTop: '2px', textTransform: 'capitalize' }}>
                        {modelName.replace(/_/g, ' ')}
                      </p>
                    </div>
                    <div style={{
                      width: '8px', height: '8px', borderRadius: '50%',
                      backgroundColor: hasMetrics ? '#34a853' : '#70757a',
                      flexShrink: 0
                    }} />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Detail panel */}
          {selectedExp && (
            <div className="glass-panel" style={{ padding: '28px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '24px' }}>
                <div>
                  <h2 style={{ fontSize: '22px', fontWeight: 500, color: '#202124' }}>{selectedExp.experiment_id}</h2>
                  <p style={{ color: '#5f6368', fontSize: '13px', marginTop: '4px', textTransform: 'capitalize' }}>
                    {String((selectedExp.config as Record<string,string>)?.experiment_name ?? '').replace(/_/g, ' ')}
                  </p>
                </div>
                <span style={{ fontSize: '12px', padding: '4px 12px', borderRadius: '12px', backgroundColor: '#e6f4ea', color: '#137333', fontWeight: 600 }}>
                  Completed
                </span>
              </div>

              {/* Metrics */}
              {Object.keys(selectedExp.metrics).length > 0 && (
                <div style={{ marginBottom: '28px' }}>
                  <p style={{ fontSize: '11px', color: '#5f6368', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '14px', fontWeight: 600 }}>Metrics</p>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(140px, 1fr))', gap: '12px' }}>
                    {Object.entries(selectedExp.metrics).map(([k, v]) => {
                      const color = getColor(k);
                      return (
                        <div key={k} style={{ backgroundColor: '#f8f9fa', border: '1px solid #dadce0', borderRadius: '6px', padding: '14px', borderTop: `3px solid ${color}` }}>
                          <p style={{ fontSize: '10px', color: '#5f6368', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
                            {k.replace(/_/g, ' ')}
                          </p>
                          <p style={{ fontSize: '20px', fontWeight: 500, marginTop: '6px', color }}>{fmt(v)}</p>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Config */}
              <div>
                <p style={{ fontSize: '11px', color: '#5f6368', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '14px', fontWeight: 600 }}>Config Snapshot</p>
                <div style={{ backgroundColor: '#f1f3f4', border: '1px solid #dadce0', borderRadius: '6px', padding: '18px', fontFamily: 'monospace', fontSize: '13px', lineHeight: '2', overflowX: 'auto', color: '#202124' }}>
                  {Object.entries(selectedExp.config).map(([k, v]) => (
                    <div key={k} style={{ display: 'flex', gap: '8px' }}>
                      <span style={{ color: '#1a73e8', minWidth: '180px' }}>{k}</span>
                      <span style={{ color: '#5f6368' }}>:</span>
                      <span style={{ color: '#34a853' }}>{fmt(v)}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
