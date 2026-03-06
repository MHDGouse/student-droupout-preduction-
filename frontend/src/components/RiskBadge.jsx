export default function RiskBadge({ level }) {
    const cls = level === 'LOW RISK' ? 'low' : level === 'MEDIUM RISK' ? 'medium' : 'high'
    const icon = cls === 'low' ? '✅' : cls === 'medium' ? '⚠️' : '🔴'
    return (
        <span className={`risk-badge ${cls}`}>
            {icon} {level}
        </span>
    )
}
