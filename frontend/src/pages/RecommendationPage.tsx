import React, { useState } from 'react';

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

interface FeedItem {
  post_id: string;
  score: number;
}

export default function RecommendationPage() {
  const [userId, setUserId] = useState('1');
  const [numResults, setNumResults] = useState(10);
  const [retrieverType, setRetrieverType] = useState('random');
  const [rankerType, setRankerType] = useState('random_forest');
  const [feedItems, setFeedItems] = useState<FeedItem[]>([]);
  const [latency, setLatency] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const fetchFeed = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const response = await fetch(`${API}/feed`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          user_id: userId,
          num_results: numResults,
          retriever_type: retrieverType,
          ranker_type: rankerType
        })
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to generate recommendation feed.');
      }
      setFeedItems(data.items || []);
      setLatency(data.latency_ms || 0);
    } catch (e: any) {
      console.error(e);
      setErrorMsg(e.message || 'Server error. Ensure database files exist and models are trained.');
      setFeedItems([]);
      setLatency(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', maxWidth: '1200px' }}>
      <div style={{ borderBottom: '1px solid #dadce0', paddingBottom: '16px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 400, color: '#202124', marginBottom: '8px' }}>Feed Viewer</h1>
        <p style={{ color: '#5f6368', fontSize: '14px' }}>Query the recommendation engine and preview custom generated feeds list.</p>
      </div>

      {/* Query Parameters Panel */}
      <div className="glass-panel" style={{ display: 'flex', flexWrap: 'wrap', gap: '20px', alignItems: 'flex-end', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <label style={{ fontSize: '12px', color: '#5f6368', fontWeight: 600 }}>User ID</label>
          <input 
            type="text" 
            value={userId} 
            onChange={(e) => setUserId(e.target.value)}
            style={{ width: '120px' }}
          />
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <label style={{ fontSize: '12px', color: '#5f6368', fontWeight: 600 }}>Results Limit</label>
          <input 
            type="number" 
            value={numResults} 
            onChange={(e) => setNumResults(parseInt(e.target.value) || 10)}
            style={{ width: '100px' }}
          />
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <label style={{ fontSize: '12px', color: '#5f6368', fontWeight: 600 }}>Retriever</label>
          <select 
            value={retrieverType} 
            onChange={(e) => setRetrieverType(e.target.value)}
            style={{ minWidth: '160px' }}
          >
            <option value="random">Random Retriever</option>
            <option value="faiss">FAISS Retriever</option>
            <option value="hybrid">Hybrid Retriever</option>
          </select>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <label style={{ fontSize: '12px', color: '#5f6368', fontWeight: 600 }}>Ranker Model</label>
          <select 
            value={rankerType} 
            onChange={(e) => setRankerType(e.target.value)}
            style={{ minWidth: '160px' }}
          >
            <option value="random_forest">Random Forest</option>
            <option value="xgboost">XGBoost</option>
            <option value="lightgbm">LightGBM</option>
            <option value="neural">Neural Ranker</option>
          </select>
        </div>

        <button 
          onClick={fetchFeed}
          disabled={loading}
          className="primary"
          style={{ height: '40px', padding: '0 24px' }}
        >
          {loading ? 'Generating…' : 'Generate Feed'}
        </button>
      </div>

      {/* Info Messages */}
      {latency !== null && (
        <div style={{ fontSize: '14px', color: '#137333', backgroundColor: '#e6f4ea', padding: '12px 16px', borderRadius: '4px', border: '1px solid #ceead6', display: 'inline-flex', alignSelf: 'flex-start' }}>
          Query processed successfully in <strong>&nbsp;{latency.toFixed(2)} ms</strong>
        </div>
      )}

      {errorMsg && (
        <div style={{ fontSize: '14px', color: '#c5221f', backgroundColor: '#fce8e6', padding: '12px 16px', borderRadius: '4px', border: '1px solid #fad2cf', display: 'inline-flex', alignSelf: 'flex-start' }}>
          <strong>Error:</strong>&nbsp;{errorMsg}
        </div>
      )}

      {/* Feed Output */}
      <div className="glass-panel" style={{ minHeight: '300px', backgroundColor: '#ffffff', border: '1px solid #dadce0', borderRadius: '8px' }}>
        <h2 style={{ fontSize: '18px', marginBottom: '20px', fontWeight: 500, color: '#202124' }}>Ranked Feed Output</h2>
        
        {feedItems.length > 0 ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {feedItems.map((item, index) => (
              <div key={item.post_id} style={{ 
                display: 'flex', 
                justifyContent: 'space-between', 
                alignItems: 'center',
                padding: '12px 16px', 
                backgroundColor: '#f8f9fa', 
                borderRadius: '6px', 
                border: '1px solid #dadce0' 
              }}>
                <span style={{ fontSize: '14px', color: '#202124' }}>
                  <strong style={{ color: '#1a73e8', marginRight: '12px' }}>#{index + 1}</strong>
                  Post ID: <span style={{ fontFamily: 'monospace' }}>{item.post_id}</span>
                </span>
                <span style={{ fontSize: '14px', color: '#137333', fontWeight: 600, backgroundColor: '#e6f4ea', padding: '4px 10px', borderRadius: '12px' }}>
                  Score: {item.score.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: '200px', color: '#5f6368' }}>
            <p>No feed generated yet. Click "Generate Feed" above to retrieve items.</p>
          </div>
        )}
      </div>
    </div>
  );
}
