import { useEffect, useState } from 'react'
import { getHealth, getModelInfo } from '../api/client'
import StatCard from '../components/StatCard'

export default function Dashboard() {
    const [health, setHealth] = useState(null)
    const [info, setInfo] = useState(null)
    const [error, setError] = useState(null)

    useEffect(() => {
        getHealth()
            .then(setHealth)
            .catch(() => setError('Backend offline or not reachable.'))

        getModelInfo()
            .then(setInfo)
            .catch(() => { })
    }, [])

    return (
        <div className="page app-container">
            <div className="page-header">
                <h1>🎓 Dashboard</h1>
                <p>Model health and performance overview</p>
            </div>

            {/* Health status */}
            <div className="row mt-2">
                <span className="section-title" style={{ marginBottom: 0 }}>API Status</span>
                {health ? (
                    <span className="health-pill ok">
                        <span className="pulse" /> Online
                    </span>
                ) : error ? (
                    <span className="health-pill err">
                        🔴 Offline — {error}
                    </span>
                ) : (
                    <span className="health-pill err" style={{ opacity: 0.5 }}>
                        Checking…
                    </span>
                )}
            </div>

            {/* Model info cards */}
            {info && (
                <>
                    <div className="card-grid mt-3">
                        <StatCard
                            label="Model Type"
                            value={info.model_type}
                            sub="Trained with SMOTE"
                            color="var(--indigo-light)"
                        />
                        <StatCard
                            label="Hold-out Accuracy"
                            value={`${(info.hold_out_accuracy * 100).toFixed(2)}%`}
                            sub="On unseen test split"
                            color="var(--emerald)"
                        />
                        <StatCard
                            label="CV Accuracy (mean)"
                            value={`${(info.cv_accuracy_mean * 100).toFixed(2)}%`}
                            sub={`±${(info.cv_accuracy_std * 100).toFixed(2)}% — 5-fold stratified`}
                            color="var(--emerald)"
                        />
                        <StatCard
                            label="Training Samples"
                            value={info.n_training_samples.toLocaleString()}
                            sub={`SMOTE applied: ${info.smote_applied ? 'Yes' : 'No'}`}
                        />
                        <StatCard
                            label="Estimators"
                            value={info.n_estimators}
                            sub="Random Forest trees"
                            color="var(--indigo-light)"
                        />
                        <StatCard
                            label="Features"
                            value={info.features.length}
                            sub="Input features used"
                        />
                    </div>

                    {/* Target classes */}
                    <div className="card mt-3">
                        <div className="section-title">Target Class Encodings</div>
                        <div className="row" style={{ gap: '1.5rem', flexWrap: 'wrap' }}>
                            {Object.entries(info.target_classes).map(([k, v]) => (
                                <div key={k} style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                                    <span
                                        style={{
                                            display: 'inline-block',
                                            width: 10,
                                            height: 10,
                                            borderRadius: '50%',
                                            background: k === '0' ? 'var(--red)' : 'var(--emerald)',
                                        }}
                                    />
                                    <span style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
                                        Class {k}:{' '}
                                        <strong style={{ color: 'var(--text-primary)' }}>{v}</strong>
                                    </span>
                                </div>
                            ))}
                        </div>
                    </div>

                    {/* Feature list */}
                    <div className="card mt-2">
                        <div className="section-title">Feature List ({info.features.length} features)</div>
                        <div
                            style={{
                                display: 'grid',
                                gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))',
                                gap: '0.4rem',
                            }}
                        >
                            {info.features.map((f, i) => (
                                <div
                                    key={f}
                                    style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'flex', gap: '0.5rem' }}
                                >
                                    <span style={{ color: 'var(--text-muted)', minWidth: '1.5rem' }}>{i + 1}.</span>
                                    {f}
                                </div>
                            ))}
                        </div>
                    </div>
                </>
            )}

            {!info && !error && (
                <div className="card mt-3" style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '3rem' }}>
                    <div className="spinner" style={{ margin: '0 auto 1rem' }} />
                    Loading model info…
                </div>
            )}
        </div>
    )
}
