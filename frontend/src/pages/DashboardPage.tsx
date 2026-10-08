import React, { useEffect, useState } from 'react';

const API =  'http://localhost:8000';

interface Experiment {
  experiment_id: string;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

export default function DashboardPage() {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API}/experiments`)
      .then((r) => r.json())
      .then((data) => { setExperiments(data); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  const modelsWithMetrics = experiments.filter(
    (e) => e.metrics && Object.keys(e.metrics).length > 0
  ).length;

  const statCard = (
    label: string,
    value: string | number,
    sub: string,
    accent: string
  ) => (
    <div className="glass-panel" style={{ position: 'relative', overflow: 'hidden', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
      <div style={{ position: 'absolute', top: 0, left: 0, width: '4px', height: '100%', background: accent }} />
      <h3 style={{ color: '#5f6368', fontSize: '11px', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '8px', paddingLeft: '12px', fontWeight: 600 }}>{label}</h3>
      <p style={{ fontSize: '36px', fontWeight: 500, paddingLeft: '12px', color: '#202124', fontFamily: 'var(--font-family)', marginBottom: '4px' }}>
        {loading ? '…' : value}
      </p>
      <span style={{ fontSize: '12px', color: '#70757a', paddingLeft: '12px' }}>{sub}</span>
    </div>
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      {/* Header */}
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Dashboard Overview</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>Live metrics from model registry and experiment tracker.</p>
      </div>

      {/* Stat Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '20px' }}>
        {statCard('Active Models', 3, 'RF · XGBoost · LightGBM', '#1a73e8')}
        {statCard('Experiments', experiments.length, 'Tracked training runs', '#34a853')}
        {statCard('Runs with Metrics', modelsWithMetrics, 'Evaluations logged', '#fbbc05')}
        {statCard('Architecture', 'Two-Stage', 'Retrieval → Ranking', '#ea4335')}
      </div>

      {/* Experiment Quick View */}
      <div className="glass-panel" style={{ backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
        <h2 style={{ fontSize: '18px', marginBottom: '20px', fontWeight: 500, color: '#202124' }}>Recent Experiments</h2>
        {loading ? (
          <p style={{ color: '#5f6368', fontSize: '14px' }}>Loading…</p>
        ) : experiments.length === 0 ? (
          <p style={{ color: '#5f6368', fontSize: '14px' }}>
            No experiments found. Run <code>python -m scripts.train --model-type xgboost</code> to get started.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {experiments.slice(-4).reverse().map((exp) => {
              const modelName = (exp.config as Record<string, string>)?.experiment_name ?? exp.experiment_id;
              const trainingTime = (exp.metrics as Record<string, number>)?.training_time_s;
              return (
                <div key={exp.experiment_id} style={{
                  display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                  padding: '14px 16px', borderRadius: '6px',
                  backgroundColor: '#f8f9fa', border: '1px solid #dadce0'
                }}>
                  <div>
                    <span style={{ fontSize: '14px', fontWeight: 600, color: '#1a73e8' }}>{exp.experiment_id}</span>
                    <p style={{ fontSize: '12px', color: '#5f6368', marginTop: '2px' }}>{String(modelName)}</p>
                  </div>
                  <div style={{ display: 'flex', gap: '16px', alignItems: 'center' }}>
                    {trainingTime !== undefined && (
                      <span style={{ fontSize: '12px', color: '#5f6368' }}>
                        {trainingTime.toFixed(1)}s train time
                      </span>
                    )}
                    <span style={{ fontSize: '12px', padding: '3px 10px', borderRadius: '12px', backgroundColor: '#e6f4ea', color: '#137333', fontWeight: 500 }}>
                      Logged
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
