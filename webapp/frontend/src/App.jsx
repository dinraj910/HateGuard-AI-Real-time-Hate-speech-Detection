import { useState, useEffect } from 'react'
import Feed from './components/Feed'

const SEED_COMMENTS = [
  { id: 1, username: 'sarah_codes', text: 'This is such great work! Keep it up', avatar: 'SC' },
  { id: 2, username: 'dev_michael', text: 'Interesting approach, how does it handle sarcasm?', avatar: 'DM' },
  { id: 3, username: 'anon_user99', text: 'shut up you stupid idiot nobody cares lmao', avatar: 'AU' },
  { id: 4, username: 'tech_janelle', text: 'Love what you are building for safer platforms', avatar: 'TJ' },
]

export default function App() {
  const [model, setModel] = useState('bilstm')
  const [threshold, setThreshold] = useState(0.35)
  const [availableModels, setAvailableModels] = useState([])
  const [serverStatus, setServerStatus] = useState('connecting')
  const [latestResult, setLatestResult] = useState(null)

  useEffect(() => {
    fetch('/api/models')
      .then(r => r.json())
      .then(data => {
        setAvailableModels(data.available)
        setServerStatus('connected')
      })
      .catch(() => setServerStatus('disconnected'))
  }, [])

  return (
    <div className="app-root">
      {/* Navbar */}
      <nav className="navbar navbar-dark bg-dark sticky-top">
        <div className="container">
          <span className="navbar-brand d-flex align-items-center gap-2 mb-0">
            <i className="bi bi-shield-check"></i>
            <span className="fw-semibold">HateGuard AI</span>
            <small className="text-white-50 d-none d-sm-inline">Content Moderation</small>
          </span>
          <span
            className={`badge ${
              serverStatus === 'connected'
                ? 'bg-success'
                : serverStatus === 'connecting'
                ? 'bg-warning text-dark'
                : 'bg-danger'
            }`}
          >
            {serverStatus === 'connected'
              ? 'Model Active'
              : serverStatus === 'connecting'
              ? 'Connecting...'
              : 'Server Offline'}
          </span>
        </div>
      </nav>

      <div className="container py-4">
        <div className="row justify-content-center">
          {/* Feed column */}
          <div className="col-lg-6 col-md-8">
            <Feed
              model={model}
              threshold={threshold}
              seedComments={SEED_COMMENTS}
              onResult={setLatestResult}
            />
          </div>

          {/* Sidebar */}
          <div className="col-lg-4 col-md-4 mt-3 mt-md-0">
            {/* Model selector */}
            <div className="card sidebar-card mb-3">
              <div className="card-body">
                <h6 className="card-title mb-2">
                  <i className="bi bi-cpu me-1"></i> Model
                </h6>
                <select
                  className="form-select form-select-sm"
                  value={model}
                  onChange={e => setModel(e.target.value)}
                >
                  {availableModels.length > 0 ? (
                    availableModels.map(m => (
                      <option key={m} value={m}>
                        {m === 'bilstm' ? 'BiLSTM (Primary)' : 'BiGRU (Comparison)'}
                      </option>
                    ))
                  ) : (
                    <option disabled>Loading models...</option>
                  )}
                </select>
              </div>
            </div>

            {/* Threshold control */}
            <div className="card sidebar-card mb-3">
              <div className="card-body">
                <h6 className="card-title mb-2">
                  <i className="bi bi-sliders me-1"></i> Hate Threshold: {threshold.toFixed(2)}
                </h6>
                <input
                  type="range"
                  className="form-range"
                  min="0.10"
                  max="0.80"
                  step="0.05"
                  value={threshold}
                  onChange={e => setThreshold(parseFloat(e.target.value))}
                />
                <div className="d-flex justify-content-between">
                  <small className="text-muted">High Recall</small>
                  <small className="text-muted">High Precision</small>
                </div>
              </div>
            </div>

            {/* Legend */}
            <div className="card sidebar-card mb-3">
              <div className="card-body">
                <h6 className="card-title mb-2">
                  <i className="bi bi-palette me-1"></i> Classification
                </h6>
                <div className="d-flex flex-column gap-2">
                  <div className="d-flex align-items-center gap-2">
                    <span className="badge bg-danger">hate</span>
                    <small>Blocked — hateful content</small>
                  </div>
                  <div className="d-flex align-items-center gap-2">
                    <span className="badge bg-warning text-dark">offensive</span>
                    <small>Warning — offensive language</small>
                  </div>
                  <div className="d-flex align-items-center gap-2">
                    <span className="badge bg-success">neither</span>
                    <small>Safe — no issues detected</small>
                  </div>
                </div>
              </div>
            </div>

            {/* Latest analysis */}
            {latestResult && (
              <div className="card sidebar-card mb-3">
                <div className="card-body">
                  <h6 className="card-title mb-2">
                    <i className="bi bi-graph-up me-1"></i> Latest Analysis
                  </h6>
                  <div className="mb-2">
                    <small className="text-muted d-block">Original</small>
                    <small className="fw-medium">{latestResult.text}</small>
                  </div>
                  <div className="mb-2">
                    <small className="text-muted d-block">Preprocessed</small>
                    <small className="font-monospace" style={{ fontSize: '0.75rem' }}>
                      {latestResult.cleaned}
                    </small>
                  </div>
                  <div className="mb-2">
                    <small className="text-muted d-block">Verdict</small>
                    <span
                      className={`badge ${
                        latestResult.prediction === 'hate'
                          ? 'bg-danger'
                          : latestResult.prediction === 'offensive'
                          ? 'bg-warning text-dark'
                          : 'bg-success'
                      }`}
                    >
                      {latestResult.prediction}
                    </span>
                    <small className="text-muted ms-2">
                      ({(latestResult.confidence * 100).toFixed(1)}%)
                    </small>
                  </div>
                  <small className="text-muted d-block mb-1">Probabilities</small>
                  {['hate', 'offensive', 'neither'].map(label => {
                    const pct = (latestResult.probabilities[label] * 100).toFixed(1)
                    const color =
                      label === 'hate' ? '#dc3545' : label === 'offensive' ? '#ffc107' : '#198754'
                    return (
                      <div key={label} className="mb-1">
                        <div className="d-flex justify-content-between">
                          <small>{label}</small>
                          <small className="fw-medium">{pct}%</small>
                        </div>
                        <div className="progress" style={{ height: 6 }}>
                          <div
                            className="progress-bar"
                            style={{ width: `${pct}%`, backgroundColor: color }}
                          />
                        </div>
                      </div>
                    )
                  })}
                  <div className="mt-2">
                    <small className="text-muted">
                      Model: <strong>{latestResult.model?.toUpperCase()}</strong>
                    </small>
                  </div>
                </div>
              </div>
            )}

            {/* About */}
            <div className="card sidebar-card">
              <div className="card-body">
                <h6 className="card-title mb-2">
                  <i className="bi bi-info-circle me-1"></i> About
                </h6>
                <small className="text-muted">
                  Real-time hate speech detection for social media comments. Built
                  with <strong>BiLSTM</strong> &amp; <strong>GRU</strong> models
                  trained on the Davidson 2017 dataset (24,802 tweets, 3-class).
                  Preprocessing includes emoji tokenization, elongation normalization,
                  and GloVe 100d embeddings. Optimized for high recall on the hate
                  class using Focal Loss + class weights.
                </small>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
