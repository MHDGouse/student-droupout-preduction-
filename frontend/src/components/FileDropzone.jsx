import { useState, useRef } from 'react'

export default function FileDropzone({ onFileSelected }) {
    const [dragging, setDragging] = useState(false)
    const [fileName, setFileName] = useState(null)
    const inputRef = useRef()

    const handleFile = (file) => {
        if (!file) return
        setFileName(file.name)
        onFileSelected(file)
    }

    const onDrop = (e) => {
        e.preventDefault()
        setDragging(false)
        const file = e.dataTransfer.files?.[0]
        if (file && file.name.endsWith('.csv')) handleFile(file)
    }

    const onInputChange = (e) => {
        handleFile(e.target.files?.[0])
    }

    return (
        <div
            className={`dropzone ${dragging ? 'drag-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current.click()}
            role="button"
            aria-label="Upload CSV file"
        >
            <div className="dz-icon">📂</div>
            {fileName ? (
                <>
                    <h3>📄 {fileName}</h3>
                    <p>Click to replace</p>
                </>
            ) : (
                <>
                    <h3>Drop your CSV file here</h3>
                    <p>or click to browse — only .csv files accepted</p>
                </>
            )}
            <input
                ref={inputRef}
                type="file"
                accept=".csv"
                onChange={onInputChange}
                style={{ display: 'none' }}
                id="csv-file-input"
            />
        </div>
    )
}
