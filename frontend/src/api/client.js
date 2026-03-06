import axios from 'axios'

const BASE = '/api'

export async function getHealth() {
    const { data } = await axios.get(`${BASE}/health`)
    return data
}

export async function getModelInfo() {
    const { data } = await axios.get(`${BASE}/model/info`)
    return data
}

export async function predictSingle(studentFeatures) {
    const { data } = await axios.post(`${BASE}/predict`, studentFeatures)
    return data
}

export async function predictBatch(file) {
    const formData = new FormData()
    formData.append('file', file)
    const { data } = await axios.post(`${BASE}/predict/batch`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        responseType: 'blob',
    })
    return data
}
