import { useState } from 'react'
import { predictSingle } from '../api/client'
import RiskBadge from '../components/RiskBadge'
import DonutChart from '../components/DonutChart'

/* ─── Field definitions grouped by tab ────────────────────────────────────── */
const TABS = [
    {
        id: 'enrolment',
        label: '📋 Enrolment',
        fields: [
            { key: 'marital_status', label: 'Marital Status', type: 'select', options: [[1, 'Single'], [2, 'Married'], [3, 'Widower'], [4, 'Divorced'], [5, 'Facto Union'], [6, 'Legally Separated']] },
            { key: 'application_mode', label: 'Application Mode', type: 'number', placeholder: '1–57 (regime code)' },
            { key: 'application_order', label: 'Application Order', type: 'number', min: 0, max: 9, placeholder: '0–9' },
            { key: 'course', label: 'Course Code', type: 'number', placeholder: 'e.g. 33' },
            { key: 'daytime_evening_attendance', label: 'Attendance', type: 'select', options: [[1, 'Daytime'], [0, 'Evening']] },
            { key: 'previous_qualification', label: 'Previous Qualification', type: 'number', placeholder: '1–43 (code)' },
        ],
    },
    {
        id: 'personal',
        label: '👤 Personal',
        fields: [
            { key: 'mothers_qualification', label: "Mother's Qualification", type: 'number', placeholder: 'code' },
            { key: 'fathers_qualification', label: "Father's Qualification", type: 'number', placeholder: 'code' },
            { key: 'mothers_occupation', label: "Mother's Occupation", type: 'number', placeholder: 'code' },
            { key: 'fathers_occupation', label: "Father's Occupation", type: 'number', placeholder: 'code' },
            { key: 'displaced', label: 'Displaced', type: 'select', options: [[1, 'Yes'], [0, 'No']] },
            { key: 'educational_special_needs', label: 'Special Edu Needs', type: 'select', options: [[1, 'Yes'], [0, 'No']] },
            { key: 'debtor', label: 'Debtor', type: 'select', options: [[1, 'Yes'], [0, 'No']] },
            { key: 'tuition_fees_up_to_date', label: 'Tuition Up to Date', type: 'select', options: [[1, 'Yes'], [0, 'No']] },
            { key: 'gender', label: 'Gender', type: 'select', options: [[1, 'Male'], [0, 'Female']] },
            { key: 'scholarship_holder', label: 'Scholarship Holder', type: 'select', options: [[1, 'Yes'], [0, 'No']] },
            { key: 'age_at_enrollment', label: 'Age at Enrollment', type: 'number', min: 15, max: 70, placeholder: 'e.g. 20' },
            { key: 'international', label: 'International', type: 'select', options: [[1, 'Yes'], [0, 'No']] },
        ],
    },
    {
        id: 'sem1',
        label: '📚 Semester 1',
        fields: [
            { key: 'cu_1st_sem_credited', label: 'Units Credited', type: 'number', min: 0, placeholder: '0' },
            { key: 'cu_1st_sem_enrolled', label: 'Units Enrolled', type: 'number', min: 0, placeholder: '6' },
            { key: 'cu_1st_sem_evaluations', label: 'Units Evaluated', type: 'number', min: 0, placeholder: '6' },
            { key: 'cu_1st_sem_approved', label: 'Units Approved', type: 'number', min: 0, placeholder: '6' },
            { key: 'cu_1st_sem_grade', label: 'Average Grade (0–20)', type: 'number', step: '0.1', placeholder: '13.5' },
            { key: 'cu_1st_sem_without_evaluations', label: 'Without Evaluations', type: 'number', min: 0, placeholder: '0' },
        ],
    },
    {
        id: 'sem2',
        label: '📚 Semester 2',
        fields: [
            { key: 'cu_2nd_sem_credited', label: 'Units Credited', type: 'number', min: 0, placeholder: '0' },
            { key: 'cu_2nd_sem_enrolled', label: 'Units Enrolled', type: 'number', min: 0, placeholder: '6' },
            { key: 'cu_2nd_sem_evaluations', label: 'Units Evaluated', type: 'number', min: 0, placeholder: '6' },
            { key: 'cu_2nd_sem_approved', label: 'Units Approved', type: 'number', min: 0, placeholder: '6' },
            { key: 'cu_2nd_sem_grade', label: 'Average Grade (0–20)', type: 'number', step: '0.1', placeholder: '13.5' },
            { key: 'cu_2nd_sem_without_evaluations', label: 'Without Evaluations', type: 'number', min: 0, placeholder: '0' },
        ],
    },
    {
        id: 'macro',
        label: '📈 Macro',
        fields: [
            { key: 'unemployment_rate', label: 'Unemployment Rate (%)', type: 'number', step: '0.1', placeholder: '10.8' },
            { key: 'inflation_rate', label: 'Inflation Rate (%)', type: 'number', step: '0.1', placeholder: '1.4' },
            { key: 'gdp', label: 'GDP Growth Rate', type: 'number', step: '0.01', placeholder: '1.74' },
        ],
    },
]

/* Default form values */
const DEFAULTS = {
    marital_status: 1, application_mode: 8, application_order: 5, course: 33,
    daytime_evening_attendance: 1, previous_qualification: 1,
    mothers_qualification: 13, fathers_qualification: 10,
    mothers_occupation: 6, fathers_occupation: 10,
    displaced: 1, educational_special_needs: 0, debtor: 0,
    tuition_fees_up_to_date: 1, gender: 1, scholarship_holder: 0,
    age_at_enrollment: 20, international: 0,
    cu_1st_sem_credited: 0, cu_1st_sem_enrolled: 6, cu_1st_sem_evaluations: 6,
    cu_1st_sem_approved: 6, cu_1st_sem_grade: 13.5, cu_1st_sem_without_evaluations: 0,
    cu_2nd_sem_credited: 0, cu_2nd_sem_enrolled: 6, cu_2nd_sem_evaluations: 6,
    cu_2nd_sem_approved: 6, cu_2nd_sem_grade: 13.5, cu_2nd_sem_without_evaluations: 0,
    unemployment_rate: 10.8, inflation_rate: 1.4, gdp: 1.74,
}

export default function Predict() {
    const [activeTab, setActiveTab] = useState('enrolment')
    const [form, setForm] = useState(DEFAULTS)
    const [result, setResult] = useState(null)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState(null)

    const handleChange = (key, val) => {
        setForm((f) => ({ ...f, [key]: val === '' ? '' : Number(val) }))
    }

    const handleSubmit = async (e) => {
        e.preventDefault()
        setLoading(true)
        setError(null)
        setResult(null)
        try {
            const data = await predictSingle(form)
            setResult(data)
        } catch (err) {
            setError(err.response?.data?.detail || 'Prediction failed. Is the backend running?')
        } finally {
            setLoading(false)
        }
    }

    const currentTab = TABS.find((t) => t.id === activeTab)

    return (
        <div className="page app-container">
            <div className="page-header">
                <h1>🔍 Single Student Prediction</h1>
                <p>Fill in the student's details across all tabs, then click <strong>Predict</strong>.</p>
            </div>

            <form onSubmit={handleSubmit}>
                {/* Tabs */}
                <div className="tabs">
                    {TABS.map((t) => (
                        <button
                            key={t.id}
                            type="button"
                            className={`tab-btn${activeTab === t.id ? ' active' : ''}`}
                            onClick={() => setActiveTab(t.id)}
                        >
                            {t.label}
                        </button>
                    ))}
                </div>

                {/* Tab fields */}
                <div className="card">
                    <div className="section-title">{currentTab.label}</div>
                    <div className="form-grid">
                        {currentTab.fields.map(({ key, label, type, options, ...rest }) => (
                            <div className="form-group" key={key}>
                                <label className="form-label" htmlFor={key}>{label}</label>
                                {type === 'select' ? (
                                    <select
                                        id={key}
                                        className="form-select"
                                        value={form[key]}
                                        onChange={(e) => handleChange(key, e.target.value)}
                                    >
                                        {options.map(([val, lbl]) => (
                                            <option key={val} value={val}>{lbl}</option>
                                        ))}
                                    </select>
                                ) : (
                                    <input
                                        id={key}
                                        type="number"
                                        className="form-input"
                                        value={form[key]}
                                        onChange={(e) => handleChange(key, e.target.value)}
                                        {...rest}
                                    />
                                )}
                            </div>
                        ))}
                    </div>
                </div>

                {/* Tab nav + submit */}
                <div className="row mt-3">
                    <div style={{ display: 'flex', gap: '0.5rem' }}>
                        {TABS.map((t, i) => {
                            const cur = TABS.findIndex((x) => x.id === activeTab)
                            if (i === cur - 1)
                                return (
                                    <button key="prev" type="button" className="btn btn-secondary" onClick={() => setActiveTab(t.id)}>
                                        ← Back
                                    </button>
                                )
                            if (i === cur + 1)
                                return (
                                    <button key="next" type="button" className="btn btn-secondary" onClick={() => setActiveTab(t.id)}>
                                        Next →
                                    </button>
                                )
                            return null
                        })}
                    </div>
                    <div className="spacer" />
                    <button type="submit" className="btn btn-primary" disabled={loading} id="predict-single-btn">
                        {loading ? '⏳ Predicting…' : '🚀 Predict'}
                    </button>
                </div>
            </form>

            {/* Error */}
            {error && (
                <div
                    className="card mt-3"
                    style={{ border: '1px solid rgba(239,68,68,0.4)', color: 'var(--red)', fontSize: '0.9rem' }}
                >
                    ⚠️ {error}
                </div>
            )}

            {/* Result */}
            {result && (
                <div className="result-card" id="prediction-result">
                    {/* Donut */}
                    <DonutChart
                        pct={result.probability_dropout * 100}
                        color={result.prediction === 'Dropout' ? '#ef4444' : '#10b981'}
                        size={140}
                        label="Dropout Probability"
                    />

                    {/* Verdict */}
                    <div className="result-verdict" style={{ flex: 1 }}>
                        <div className="verdict-label">Prediction</div>
                        <div className={`verdict-text ${result.prediction.toLowerCase()}`}>
                            {result.prediction === 'Dropout' ? '⚠️' : '🎓'} {result.prediction}
                        </div>
                        <RiskBadge level={result.risk_level} />

                        {/* Probability bars */}
                        <div className="prob-bar-wrap mt-2">
                            <div className="prob-bar-label">
                                <span>Dropout</span>
                                <span>{(result.probability_dropout * 100).toFixed(1)}%</span>
                            </div>
                            <div className="prob-bar">
                                <div
                                    className="prob-bar-fill dropout"
                                    style={{ width: `${result.probability_dropout * 100}%` }}
                                />
                            </div>
                        </div>
                        <div className="prob-bar-wrap mt-1">
                            <div className="prob-bar-label">
                                <span>Graduate</span>
                                <span>{(result.probability_graduate * 100).toFixed(1)}%</span>
                            </div>
                            <div className="prob-bar">
                                <div
                                    className="prob-bar-fill graduate"
                                    style={{ width: `${result.probability_graduate * 100}%` }}
                                />
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    )
}
