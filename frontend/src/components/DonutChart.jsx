/**
 * DonutChart — pure SVG ring chart.
 * Props:
 *   pct       : 0–100 percentage to fill (e.g. 73.5 for dropout probability)
 *   color     : stroke colour for the filled arc
 *   size      : diameter in px (default 130)
 *   label     : text shown in the centre
 */
export default function DonutChart({ pct = 0, color = '#ef4444', size = 130, label }) {
    const r = (size - 20) / 2
    const circ = 2 * Math.PI * r
    const offset = circ - (pct / 100) * circ

    return (
        <div className="donut-wrap">
            <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
                {/* Track */}
                <circle
                    cx={size / 2}
                    cy={size / 2}
                    r={r}
                    fill="none"
                    stroke="rgba(255,255,255,0.07)"
                    strokeWidth={10}
                />
                {/* Fill */}
                <circle
                    cx={size / 2}
                    cy={size / 2}
                    r={r}
                    fill="none"
                    stroke={color}
                    strokeWidth={10}
                    strokeDasharray={circ}
                    strokeDashoffset={offset}
                    strokeLinecap="round"
                    transform={`rotate(-90 ${size / 2} ${size / 2})`}
                    style={{ transition: 'stroke-dashoffset 0.7s ease' }}
                />
                {/* Centre text */}
                <text
                    x={size / 2}
                    y={size / 2 + 5}
                    textAnchor="middle"
                    dominantBaseline="middle"
                    fill="#f1f5f9"
                    fontSize={size * 0.17}
                    fontWeight="800"
                    fontFamily="Inter, sans-serif"
                >
                    {pct.toFixed(1)}%
                </text>
            </svg>
            {label && <div className="donut-label">{label}</div>}
        </div>
    )
}
