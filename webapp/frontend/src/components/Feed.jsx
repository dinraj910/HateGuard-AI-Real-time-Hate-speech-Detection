import { useState, useEffect, useRef } from 'react'

// ── Comment item (handles hate-hidden state) ─────────────────────────
function CommentItem({ comment }) {
  const [expanded, setExpanded] = useState(false)

  if (!comment.prediction) {
    return (
      <div className="comment-item">
        <div className="d-flex align-items-start gap-2">
          <div className="avatar avatar-sm">{comment.avatar}</div>
          <div>
            <strong className="small">{comment.username}</strong>{' '}
            <span className="small">{comment.text}</span>
          </div>
        </div>
      </div>
    )
  }

  // Hate → hidden behind warning banner
  if (comment.prediction === 'hate' && !expanded) {
    return (
      <div className="comment-hidden-banner">
        <i className="bi bi-exclamation-triangle-fill text-danger"></i>
        <small className="text-danger fw-semibold flex-grow-1">
          Comment flagged as hateful content
        </small>
        <button
          className="btn btn-outline-secondary btn-sm py-0 px-2"
          style={{ fontSize: '0.7rem' }}
          onClick={() => setExpanded(true)}
        >
          View
        </button>
      </div>
    )
  }

  const badgeClass =
    comment.prediction === 'hate'
      ? 'bg-danger'
      : comment.prediction === 'offensive'
      ? 'bg-warning text-dark'
      : 'bg-success'

  const rowClass =
    comment.prediction === 'hate'
      ? 'comment-hate'
      : comment.prediction === 'offensive'
      ? 'comment-offensive'
      : 'comment-safe'

  return (
    <div className={`comment-item ${rowClass}`}>
      <div className="d-flex align-items-start gap-2">
        <div className="avatar avatar-sm">{comment.avatar}</div>
        <div className="flex-grow-1">
          <strong className="small">{comment.username}</strong>{' '}
          <span className={`badge ${badgeClass} ms-1`} style={{ fontSize: '0.6rem' }}>
            {comment.prediction.toUpperCase()}
          </span>
          <p
            className={`mb-0 small ${comment.prediction === 'hate' ? 'text-decoration-line-through text-muted' : ''}`}
          >
            {comment.text}
          </p>
          {comment.probabilities && (
            <div className="prob-row">
              H:{(comment.probabilities.hate * 100).toFixed(1)}%{' '}
              O:{(comment.probabilities.offensive * 100).toFixed(1)}%{' '}
              N:{(comment.probabilities.neither * 100).toFixed(1)}%
            </div>
          )}
        </div>
        {comment.prediction === 'hate' && expanded && (
          <button
            className="btn btn-link btn-sm p-0 text-muted"
            style={{ fontSize: '0.7rem' }}
            onClick={() => setExpanded(false)}
          >
            Hide
          </button>
        )}
      </div>
    </div>
  )
}

// ── Main Feed component ──────────────────────────────────────────────
export default function Feed({ model, threshold, seedComments, onResult }) {
  const [comments, setComments] = useState([])
  const [input, setInput] = useState('')
  const [analyzing, setAnalyzing] = useState(false)
  const [initialLoading, setInitialLoading] = useState(true)
  const commentsEndRef = useRef(null)

  // Analyze seed comments whenever model or threshold changes
  useEffect(() => {
    let cancelled = false
    const analyze = async () => {
      setInitialLoading(true)
      try {
        const res = await fetch('/api/predict/batch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            texts: seedComments.map(c => c.text),
            model,
            threshold,
          }),
        })
        const data = await res.json()
        if (cancelled) return
        const merged = seedComments.map((c, i) => ({ ...c, ...data.results[i] }))
        setComments(merged)
      } catch {
        if (!cancelled) setComments(seedComments)
      }
      setInitialLoading(false)
    }
    analyze()
    return () => { cancelled = true }
  }, [model, threshold])

  // Auto-scroll to latest comment
  useEffect(() => {
    commentsEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [comments])

  const handleSubmit = async e => {
    e.preventDefault()
    const trimmed = input.trim()
    if (!trimmed) return

    setAnalyzing(true)
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: trimmed, model, threshold }),
      })
      const data = await res.json()
      const newComment = {
        id: Date.now(),
        username: 'you',
        avatar: 'YO',
        text: trimmed,
        ...data,
      }
      setComments(prev => [...prev, newComment])
      onResult(data)
      setInput('')
    } catch (err) {
      console.error('Prediction failed:', err)
    }
    setAnalyzing(false)
  }

  return (
    <div className="post-card card">
      {/* Post header */}
      <div className="post-header">
        <div className="avatar" style={{ background: '#e1306c' }}>TC</div>
        <div>
          <strong style={{ fontSize: '0.9rem' }}>tech_community</strong>
          <div className="text-muted" style={{ fontSize: '0.75rem' }}>AI &amp; Technology</div>
        </div>
        <i className="bi bi-three-dots ms-auto" style={{ cursor: 'pointer' }}></i>
      </div>

      {/* Post image */}
      <div className="post-image">
        <i className="bi bi-shield-check shield-icon"></i>
        <span className="fw-semibold" style={{ fontSize: '1.1rem' }}>
          Content Moderation Demo
        </span>
        <small style={{ opacity: 0.7 }}>Powered by BiLSTM &amp; GRU</small>
      </div>

      {/* Actions bar */}
      <div className="post-actions">
        <i className="bi bi-heart"></i>
        <i className="bi bi-chat"></i>
        <i className="bi bi-send"></i>
        <i className="bi bi-bookmark ms-auto"></i>
      </div>

      {/* Likes & caption */}
      <div className="post-caption">
        <div className="fw-semibold small mb-1">2,847 likes</div>
        <p className="small mb-1">
          <strong>tech_community</strong>{' '}
          Exploring how AI can make social media safer. Our content moderation
          system flags hate speech in real-time using deep learning. Try commenting
          below to see it in action!{' '}
          <span className="text-muted">#AI #SafeSpaces #ContentModeration</span>
        </p>
        <small className="text-muted">2 HOURS AGO</small>
      </div>

      {/* Comments */}
      <div className="comments-section">
        {initialLoading ? (
          <div className="comment-loading">
            <div className="spinner-border spinner-border-sm"></div>
            <small>Analyzing comments...</small>
          </div>
        ) : (
          comments.map(c => <CommentItem key={c.id} comment={c} />)
        )}
        <div ref={commentsEndRef} />
      </div>

      {/* Comment input */}
      <div className="comment-input-area">
        <i className="bi bi-emoji-smile" style={{ fontSize: '1.2rem', opacity: 0.5 }}></i>
        <form onSubmit={handleSubmit} className="d-flex flex-grow-1 gap-2">
          <input
            type="text"
            placeholder="Add a comment..."
            value={input}
            onChange={e => setInput(e.target.value)}
            disabled={analyzing}
          />
          <button type="submit" disabled={analyzing || !input.trim()}>
            {analyzing ? (
              <span className="spinner-border spinner-border-sm"></span>
            ) : (
              'Post'
            )}
          </button>
        </form>
      </div>
    </div>
  )
}
