import { useState } from 'react'
import Papa from 'papaparse'
import { predictBatch } from '../api/client'
import FileDropzone from '../components/FileDropzone'
import RiskBadge from '../components/RiskBadge'
import DonutChart from '../components/DonutChart'
import StatCard from '../components/StatCard'

export default function BatchUpload() {
    const [file, setFile] = useState(null)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState(null)
    const [rows, setRows] = useState([])        // parsed result rows
    const [summary, setSummary] = useState(null)
    const [blobUrl, setBlobUrl] = useState(null)

    const handleFileSelected = (f) => {
        setFile(f)
        setRows([])
        setSummary(null)
        setBlobUrl(null)
        setError(null)
    }

    const handleUpload = async () => {
        if (!file) return
        setLoading(true)
        setError(null)
        try {
            const blob = await predictBatch(file)

            // Parse the returned CSV blob for display
            const text = await blob.text()
            const { data } = Papa.parse(text, { header: true, skipEmptyLines: true })
            setRows(data)

            // Compute summary stats
            const total = data.length
            const dropouts = data.filter((r) => r.Prediction === 'Dropout').length
            const grads = total - dropouts
            const highRisk = data.filter((r) => r.Risk_Level === 'HIGH RISK').length
            const medRisk = data.filter((r) => r.Risk_Level === 'MEDIUM RISK').length
            const lowRisk = data.filter((r) => r.Risk_Level === 'LOW RISK').length

            setSummary({ total, dropouts, grads, highRisk, medRisk, lowRisk })

            // Create download URL
            const url = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
            setBlobUrl(url)
        } catch (err) {
            setError(err.response?.data?.detail || 'Upload failed. Is the backend running and the model trained?')
        } finally {
            setLoading(false)
        }
    }

    // Column keys to display in the table (skip all original 33 feature cols, show only results)
    const RESULT_COLS = ['Prediction', 'Probability_Dropout', 'Probability_Graduate', 'Risk_Level']
    const INFO_COLS = ['Marital status', 'Gender', 'Age at enrollment', 'Course']

    const displayCols = rows.length
        ? [...INFO_COLS.filter((c) => rows[0][c] !== undefined), ...RESULT_COLS]
        : []

    return (
        <div className="page app-container">
            <div className="page-header">
                <h1>📁 Batch CSV Upload</h1>
                <p>Upload a CSV file with all 33 feature columns to get predictions for every student row.</p>
            </div>

            {/* Dropzone */}
            <FileDropzone onFileSelected={handleFileSelected} />

            {file && (
                <div className="row mt-3">
                    <span style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
                        Selected: <strong style={{ color: 'var(--text-primary)' }}>{file.name}</strong>
                        &nbsp;({(file.size / 1024).toFixed(1)} KB)
                    </span>
                    <div className="spacer" />
                    <button
                        id="run-batch-btn"
                        className="btn btn-primary"
                        onClick={handleUpload}
                        disabled={loading}
                    >
                        {loading ? '⏳ Predicting…' : '🚀 Run Batch Prediction'}
                    </button>
                </div>
            )}

            {/* Loading spinner */}
            {loading && (
                <div className="upload-progress">
                    <div className="spinner" />
                    Uploading and running predictions…
                </div>
            )}

            {/* Error */}
            {error && (
                <div
                    className="card mt-3"
                    style={{ border: '1px solid rgba(239,68,68,0.4)', color: 'var(--red)', fontSize: '0.9rem' }}
                >
                    ⚠️ {error}
                </div>
            )}

            {/* Summary stats */}
            {summary && (
                <>
                    <div className="card-grid mt-4">
                        <StatCard label="Total Students" value={summary.total} />
                        <StatCard
                            label="Predicted Dropout"
                            value={`${((summary.dropouts / summary.total) * 100).toFixed(1)}%`}
                            sub={`${summary.dropouts} students`}
                            color="var(--red)"
                        />
                        <StatCard
                            label="Predicted Graduate"
                            value={`${((summary.grads / summary.total) * 100).toFixed(1)}%`}
                            sub={`${summary.grads} students`}
                            color="var(--emerald)"
                        />
                        <StatCard label="High Risk" value={summary.highRisk} sub="students" color="var(--red)" />
                        <StatCard label="Medium Risk" value={summary.medRisk} sub="students" color="var(--amber)" />
                        <StatCard label="Low Risk" value={summary.lowRisk} sub="students" color="var(--emerald)" />
                    </div>

                    {/* Visual summary */}
                    <div className="card mt-3" style={{ display: 'flex', gap: '3rem', flexWrap: 'wrap', alignItems: 'center' }}>
                        <DonutChart
                            pct={(summary.dropouts / summary.total) * 100}
                            color="#ef4444"
                            size={140}
                            label="Dropout %"
                        />
                        <DonutChart
                            pct={(summary.grads / summary.total) * 100}
                            color="#10b981"
                            size={140}
                            label="Graduate %"
                        />
                        <DonutChart
                            pct={(summary.highRisk / summary.total) * 100}
                            color="#f59e0b"
                            size={140}
                            label="High Risk %"
                        />

                        <div className="spacer" />
                        {blobUrl && (
                            <a
                                href={blobUrl}
                                download="dropout_predictions.csv"
                                className="btn btn-emerald"
                                id="download-results-btn"
                            >
                                ⬇️ Download Results CSV
                            </a>
                        )}
                    </div>

                    {/* Results table */}
                    <div className="mt-4">
                        <div className="section-title">
                            Results Preview — {rows.length} rows
                        </div>
                        <div className="table-wrapper">
                            <table id="batch-results-table">
                                <thead>
                                    <tr>
                                        <th>#</th>
                                        {displayCols.map((c) => <th key={c}>{c}</th>)}
                                    </tr>
                                </thead>
                                <tbody>
                                    {rows.slice(0, 200).map((row, i) => (
                                        <tr key={i}>
                                            <td style={{ color: 'var(--text-muted)' }}>{i + 1}</td>
                                            {displayCols.map((col) => {
                                                if (col === 'Risk_Level') {
                                                    return (
                                                        <td key={col}>
                                                            <RiskBadge level={row[col]} />
                                                        </td>
                                                    )
                                                }
                                                if (col === 'Prediction') {
                                                    return (
                                                        <td
                                                            key={col}
                                                            style={{
                                                                color: row[col] === 'Dropout' ? 'var(--red)' : 'var(--emerald)',
                                                                fontWeight: 700,
                                                            }}
                                                        >
                                                            {row[col] === 'Dropout' ? '⚠️ Dropout' : '🎓 Graduate'}
                                                        </td>
                                                    )
                                                }
                                                if (col === 'Probability_Dropout' || col === 'Probability_Graduate') {
                                                    return (
                                                        <td key={col}>
                                                            {(parseFloat(row[col]) * 100).toFixed(1)}%
                                                        </td>
                                                    )
                                                }
                                                return <td key={col}>{row[col]}</td>
                                            })}
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                        {rows.length > 200 && (
                            <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: '0.5rem', textAlign: 'center' }}>
                                Showing first 200 of {rows.length} rows. Download the CSV for the full dataset.
                            </p>
                        )}
                    </div>
                </>
            )}
        </div>
    )
}
