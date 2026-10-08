import React, { useEffect, useState } from 'react';

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

interface Experiment {
  experiment_id: string;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

const MODEL_CONFIGS: Record<string, { desc: string; color: string }> = {
  random_forest: { desc: 'Baseline bagged decision trees — Scikit-learn RandomForestClassifier', color: '#1a73e8' },
  xgboost:       { desc: 'Gradient boosted trees — XGBClassifier with binary:logistic', color: '#ea4335' },
  lightgbm:      { desc: 'Fast leaf-wise tree growth — LGBMClassifier', color: '#fbbc05' },
  neural:        { desc: 'Two-tower dense neural network — PyTorch', color: '#34a853' },
};

function fmt(val: unknown): string {
  if (val === undefined || val === null) return '—';
  if (typeof val === 'number') return val % 1 === 0 ? String(val) : val.toFixed(4);
  return String(val);
}

export default function ModelRegistryPage() {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API}/experiments`)
      .then((r) => r.json())
      .then((data: Experiment[]) => { setExperiments(data); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  // Group experiments by model type using the experiment_name in config
  const modelMap: Record<string, Experiment[]> = {};
  for (const exp of experiments) {
    const name = String((exp.config as Record<string,string>)?.experiment_name ?? '');
    // e.g. "train_random_forest" → "random_forest"
    const key = name.replace('train_', '') || exp.experiment_id;
    if (!modelMap[key]) modelMap[key] = [];
    modelMap[key].push(exp);
  }

  const allModelKeys = Object.keys(MODEL_CONFIGS);
  const modelKeys = allModelKeys.filter(k => modelMap[k]?.length > 0);
  const missingKeys = allModelKeys.filter(k => !modelMap[k]?.length);

  const selectedExp = selected ? modelMap[selected]?.slice(-1)[0] : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Model Registry</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>Registered model versions with live training metrics from the experiment store.</p>
      </div>

      {loading ? (
        <div className="glass-panel" style={{ backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
          <p style={{ color: '#5f6368' }}>Loading registry…</p>
        </div>
      ) : (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>

          {/* Left: Model List */}
          <div className="glass-panel" style={{ padding: '24px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
            <h2 style={{ fontSize: '18px', fontWeight: 500, marginBottom: '20px', color: '#202124' }}>Trained Models</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {modelKeys.map((key) => {
                const info = MODEL_CONFIGS[key] ?? { desc: key, color: '#1a73e8' };
                const exps = modelMap[key] ?? [];
                const latest = exps[exps.length - 1];
                const trainTime = (latest?.metrics as Record<string, number>)?.training_time_s;
                const isSelected = selected === key;
                return (
                  <div
                    key={key}
                    onClick={() => setSelected(isSelected ? null : key)}
                    style={{
                      padding: '14px 16px', borderRadius: '6px', cursor: 'pointer',
                      border: `1px solid ${isSelected ? info.color : '#dadce0'}`,
                      backgroundColor: isSelected ? `${info.color}08` : '#f8f9fa',
                      transition: 'all 0.15s',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div>
                        <h4 style={{ fontSize: '15px', fontWeight: 600, textTransform: 'capitalize', color: isSelected ? info.color : '#202124' }}>
                          {key.replace(/_/g, ' ')}
                        </h4>
                        <p style={{ fontSize: '12px', color: '#5f6368', marginTop: '3px' }}>{info.desc}</p>
                      </div>
                      <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
                        {trainTime && (
                          <span style={{ fontSize: '11px', color: '#5f6368' }}>{trainTime.toFixed(1)}s</span>
                        )}
                        <span style={{ fontSize: '12px', padding: '3px 10px', borderRadius: '12px', backgroundColor: `${info.color}15`, color: info.color, fontWeight: 600 }}>
                          v{exps.length}
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
              {missingKeys.map((key) => {
                const info = MODEL_CONFIGS[key] ?? { desc: key, color: '#5f6368' };
                return (
                  <div key={key} style={{ padding: '14px 16px', borderRadius: '6px', border: '1px solid #dadce0', backgroundColor: '#f8f9fa', opacity: 0.5 }}>
                    <h4 style={{ fontSize: '15px', fontWeight: 600, textTransform: 'capitalize', color: '#5f6368' }}>{key.replace(/_/g, ' ')}</h4>
                    <p style={{ fontSize: '12px', color: '#5f6368', marginTop: '3px' }}>Not trained yet</p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right: Detail Panel */}
          <div className="glass-panel" style={{ padding: '24px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
            <h2 style={{ fontSize: '18px', fontWeight: 500, marginBottom: '20px', color: '#202124' }}>
              {selected ? `${selected.replace(/_/g, ' ')} — Details` : 'Select a model to inspect'}
            </h2>
            {!selectedExp ? (
              <p style={{ color: '#5f6368', fontSize: '14px' }}>Click a model on the left to see its training metadata and hyperparameters.</p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
                {/* Metrics */}
                <div>
                  <p style={{ fontSize: '11px', color: '#5f6368', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '10px', fontWeight: 600 }}>Training Metrics</p>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                    {Object.entries(selectedExp.metrics).map(([k, v]) => (
                      <div key={k} style={{ backgroundColor: '#f8f9fa', border: '1px solid #dadce0', borderRadius: '6px', padding: '12px' }}>
                        <p style={{ fontSize: '11px', color: '#5f6368', textTransform: 'capitalize' }}>{k.replace(/_/g, ' ')}</p>
                        <p style={{ fontSize: '18px', fontWeight: 500, marginTop: '4px', color: '#202124' }}>{fmt(v)}</p>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Config */}
                <div>
                  <p style={{ fontSize: '11px', color: '#5f6368', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '10px', fontWeight: 600 }}>Hyperparameters</p>
                  <div style={{ backgroundColor: '#f1f3f4', border: '1px solid #dadce0', borderRadius: '6px', padding: '14px', fontFamily: 'monospace', fontSize: '13px', lineHeight: '1.8', color: '#202124' }}>
                    {Object.entries(selectedExp.config)
                      .filter(([k]) => !['experiment_id', 'experiment_name'].includes(k))
                      .map(([k, v]) => (
                        <div key={k}>
                          <span style={{ color: '#1a73e8' }}>{k}</span>
                          <span style={{ color: '#5f6368' }}>: </span>
                          <span style={{ color: '#34a853' }}>{JSON.stringify(v)}</span>
                        </div>
                      ))}
                  </div>
                </div>

                <div style={{ fontSize: '12px', color: '#5f6368' }}>
                  Experiment ID: <span style={{ color: '#1a73e8', fontFamily: 'monospace' }}>{selectedExp.experiment_id}</span>
                </div>
              </div>
            )}
          </div>

        </div>
      )}
    </div>
  );
}
