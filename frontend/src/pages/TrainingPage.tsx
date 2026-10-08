import React, { useEffect, useState } from 'react';

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

interface Experiment {
  experiment_id: string;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

const MODEL_COLORS: Record<string, string> = {
  random_forest: '#1a73e8',
  xgboost:       '#ea4335',
  lightgbm:      '#fbbc05',
  neural:        '#34a853',
};

function getModelKey(exp: Experiment): string {
  const name = String((exp.config as Record<string,string>)?.experiment_name ?? '');
  return name.replace('train_', '') || exp.experiment_id;
}

function getColor(key: string): string {
  for (const [k, c] of Object.entries(MODEL_COLORS)) {
    if (key.includes(k)) return c;
  }
  return '#5f6368';
}

function fmt(val: unknown, decimals = 3): string {
  if (typeof val === 'number') return val.toFixed(decimals);
  return String(val ?? '—');
}

export default function TrainingPage() {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API}/experiments`)
      .then((r) => r.json())
      .then((data: Experiment[]) => { setExperiments(data); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  // Build comparison table: latest run per model
  const latestByModel: Record<string, Experiment> = {};
  for (const exp of experiments) {
    const key = getModelKey(exp);
    latestByModel[key] = exp; // overwrites → keeps latest
  }
  const tableRows = Object.entries(latestByModel);

  // Build timeline: all experiments with training time
  const timeline = [...experiments]
    .filter(e => (e.metrics as Record<string, number>).training_time_s !== undefined)
    .reverse();

  const maxTrainTime = Math.max(...timeline.map(e => (e.metrics as Record<string, number>).training_time_s), 1);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Training Analytics</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>Training metadata and per-model performance from the experiment registry.</p>
      </div>

      {loading ? (
        <div className="glass-panel" style={{ backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
          <p style={{ color: '#5f6368' }}>Loading training data…</p>
        </div>
      ) : experiments.length === 0 ? (
        <div className="glass-panel" style={{ minHeight: '300px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px', display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center' }}>
          <p style={{ color: '#5f6368', marginBottom: '12px' }}>No training runs found. Train a model first:</p>
          <code style={{ display: 'block', backgroundColor: '#f1f3f4', border: '1px solid #dadce0', color: '#1a73e8', padding: '8px 16px', borderRadius: '4px', fontSize: '13px' }}>
            python -m scripts.train --model-type xgboost
          </code>
        </div>
      ) : (
        <>
          {/* Comparison Table */}
          <div className="glass-panel" style={{ backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px', padding: '0', overflow: 'hidden' }}>
            <h2 style={{ fontSize: '18px', fontWeight: 500, margin: '24px', color: '#202124' }}>Model Comparison (Latest Runs)</h2>
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '14px' }}>
                <thead>
                  <tr style={{ backgroundColor: '#f8f9fa', borderTop: '1px solid #dadce0', borderBottom: '1px solid #dadce0' }}>
                    {['Model', 'Experiment ID', 'n_estimators', 'Max Depth / Num Leaves', 'Learning Rate', 'Train Time'].map(h => (
                      <th key={h} style={{ padding: '12px 24px', textAlign: 'left', color: '#5f6368', fontSize: '12px', textTransform: 'capitalize', letterSpacing: 'normal', fontWeight: 500, backgroundColor: 'transparent', borderBottom: 'none' }}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tableRows.map(([key, exp]) => {
                    const m = exp.metrics as Record<string, number>;
                    const c = exp.config as Record<string, Record<string, number>>;
                    const modelCfg = c[key] ?? {};
                    const color = getColor(key);
                    return (
                      <tr key={key} style={{ borderBottom: '1px solid #dadce0' }}>
                        <td style={{ padding: '14px 24px' }}>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
                            <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: color, display: 'inline-block' }} />
                            <span style={{ fontWeight: 600, textTransform: 'capitalize', color: '#202124' }}>{key.replace(/_/g, ' ')}</span>
                          </span>
                        </td>
                        <td style={{ padding: '14px 24px', color: '#1a73e8', fontFamily: 'monospace', fontSize: '13px' }}>{exp.experiment_id}</td>
                        <td style={{ padding: '14px 24px', color: '#5f6368' }}>{fmt(m?.n_estimators ?? modelCfg?.n_estimators, 0)}</td>
                        <td style={{ padding: '14px 24px', color: '#5f6368' }}>
                          {fmt(m?.max_depth ?? modelCfg?.max_depth ?? m?.num_leaves ?? modelCfg?.num_leaves, 0)}
                        </td>
                        <td style={{ padding: '14px 24px', color: '#5f6368' }}>
                          {m?.learning_rate ?? modelCfg?.learning_rate ? fmt(m?.learning_rate ?? modelCfg?.learning_rate) : '—'}
                        </td>
                        <td style={{ padding: '14px 24px' }}>
                          <span style={{ color, fontWeight: 600 }}>{fmt(m?.training_time_s, 1)}s</span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Training Time Bar Chart */}
          <div className="glass-panel" style={{ backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px', padding: '24px' }}>
            <h2 style={{ fontSize: '18px', fontWeight: 500, marginBottom: '24px', color: '#202124' }}>Training Duration Comparison</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              {timeline.map((exp) => {
                const key = getModelKey(exp);
                const color = getColor(key);
                const t = (exp.metrics as Record<string, number>).training_time_s;
                const pct = (t / maxTrainTime) * 100;
                return (
                  <div key={exp.experiment_id} style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                    <span style={{ fontSize: '12px', color: '#5f6368', fontFamily: 'monospace', minWidth: '120px', textAlign: 'right' }}>
                      {exp.experiment_id}
                    </span>
                    <div style={{ flex: 1, height: '24px', backgroundColor: '#f1f3f4', borderRadius: '4px', overflow: 'hidden' }}>
                      <div style={{
                        width: `${pct}%`, height: '100%',
                        backgroundColor: color,
                        borderRadius: '4px',
                        display: 'flex', alignItems: 'center', paddingLeft: '10px',
                        transition: 'width 0.6s ease',
                        minWidth: '60px',
                      }}>
                        <span style={{ fontSize: '11px', fontWeight: 600, color: '#fff' }}>{fmt(t, 1)}s</span>
                      </div>
                    </div>
                    <span style={{ fontSize: '12px', color, minWidth: '100px', textTransform: 'capitalize', fontWeight: 500 }}>
                      {key.replace(/_/g, ' ')}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
