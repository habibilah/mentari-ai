from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os, random, time, joblib, shap, numpy as np, pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Mentari AI Service")

# ============================================================
# 🔐 CORS Middleware
# ============================================================
origins = [
    "http://localhost",
    "http://127.0.0.1",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:8998",
    "http://127.0.0.1:8997",
    "http://mentari.test",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# ⚙️ Global Model & Status (opsional)
# ============================================================
training_status = {
    "status": "idle",
    "progress": 0,
    "message": "Belum ada proses training."
}

model = None
explainer = None
if os.path.exists("models/xgboost_model.pkl"):
    model = joblib.load("models/xgboost_model.pkl")
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
else:
    print("⚠️ Warning: Model file not found, please train the model first.")


# ============================================================
# 🏠 Root Endpoint
# ============================================================
@app.get("/")
async def root():
    return {"message": "✅ Mentari AI FastAPI is running properly"}


# ============================================================
# 🧠 Dummy XGBoost Train (JSON)
# ============================================================
class TrainRequest(BaseModel):
    records: list

@app.post("/train/xgboost")
async def train_xgboost(request: TrainRequest):
    records = request.records
    if not records:
        raise HTTPException(status_code=400, detail="Dataset kosong")

    metrics = {
        "accuracy": round(random.uniform(0.85, 0.95), 2),
        "f1_score": round(random.uniform(0.80, 0.93), 2),
        "rmse": round(random.uniform(0.10, 0.25), 2),
    }

    print(f"✅ Model XGBoost dilatih dengan {len(records)} baris data")
    return {
        "status": "success",
        "message": f"Model XGBoost berhasil dilatih ({len(records)} data).",
        "metrics": metrics
    }


# ============================================================
# 🧩 Cosine Similarity (Pegawai vs Pegawai)
# ============================================================
class SimilarityRequest(BaseModel):
    records: list

@app.post("/similarity/from_query")
async def similarity_from_query(request: SimilarityRequest):
    records = request.records
    if not records:
        raise HTTPException(status_code=400, detail="Dataset kosong")

    df = pd.DataFrame(records)
    features = ["nilai_mansoskul", "nilai_potensi", "nilai_rekam_jejak", "rata_kinerja"]

    df = df.dropna(subset=features)
    if df.empty:
        raise HTTPException(status_code=400, detail="Semua data tidak valid untuk perhitungan")

    sim_matrix = cosine_similarity(df[features])
    nips = df["nip"].tolist()

    results = []
    for i in range(len(nips)):
        for j in range(i + 1, len(nips)):
            results.append({
                "nip_a": nips[i],
                "nip_b": nips[j],
                "similarity": round(float(sim_matrix[i][j]), 4)
            })

    print(f"✅ Cosine similarity dihitung untuk {len(nips)} pegawai ({len(results)} kombinasi)")

    return {
        "status": "success",
        "message": "Cosine similarity berhasil dihitung",
        "rows": len(results),
        "data": results
    }


# ============================================================
# 🔍 Dummy Predict (untuk simulasi skor AI)
# ============================================================
class PredictRequest(BaseModel):
    nip: str
    nilai_mansoskul: float
    nilai_potensi: float
    nilai_rekam_jejak: float
    rata_kinerja: float

@app.post("/predict/xgboost")
async def predict_xgboost(data: PredictRequest):
    skor_total = (
        (0.45 * data.nilai_mansoskul)
        + (0.30 * data.nilai_potensi)
        + (0.15 * data.nilai_rekam_jejak)
        + (0.10 * data.rata_kinerja)
    )
    if skor_total >= 85:
        rekomendasi = "Kenaikan ke Madya"
    elif skor_total >= 70:
        rekomendasi = "Kenaikan ke Muda"
    else:
        rekomendasi = "Perlu Pembinaan"

    return {
        "nip": data.nip,
        "predicted_score": round(skor_total, 2),
        "recommendation": rekomendasi
    }


# ============================================================
# 🧠 Pegawai vs Jabatan (Cosine Similarity)
# ============================================================
class RecordPegawai(BaseModel):
    nip: str
    nilai_mansoskul: float
    nilai_potensi: float
    nilai_rekam_jejak: float
    rata_kinerja: float
    jabatan_target_id: str | None = None

class RecordJabatan(BaseModel):
    jabatan_id: str
    jabatan_nama: str
    nilai_mansoskul: float
    nilai_potensi: float
    nilai_rekam_jejak: float
    rata_kinerja: float

class SimilarityToJabatanRequest(BaseModel):
    pegawai: List[RecordPegawai]
    jabatan: List[RecordJabatan]


@app.post("/similarity/jabatan")
async def similarity_to_jabatan(request: SimilarityToJabatanRequest):
    start_time = time.time()

    pegawai_df = pd.DataFrame([p.dict() for p in request.pegawai])
    jabatan_df = pd.DataFrame([j.dict() for j in request.jabatan])
    features = ["nilai_mansoskul", "nilai_potensi", "nilai_rekam_jejak", "rata_kinerja"]

    if pegawai_df.empty or jabatan_df.empty:
        raise HTTPException(status_code=400, detail="Dataset kosong atau tidak valid")

    # Bersihkan nilai kosong
    pegawai_df[features] = pegawai_df[features].fillna(0).astype(float)
    jabatan_df[features] = jabatan_df[features].fillna(0).astype(float)

    results = []
    for _, jab in jabatan_df.iterrows():
        jab_vec = jab[features].values.reshape(1, -1)
        sims = cosine_similarity(pegawai_df[features], jab_vec).flatten()

        for idx, peg in pegawai_df.iterrows():
            results.append({
                "nip_a": peg["nip"],
                "nip_b": None,
                "jabatan_id_target": jab["jabatan_id"],
                "similarity": round(float(sims[idx]), 4)
            })

    print(f"✅ {len(results)} hasil similarity pegawai vs jabatan dihitung.")

    return {
        "status": "success",
        "message": "Perhitungan similarity pegawai terhadap jabatan berhasil.",
        "rows": len(results),
        "execution_time": round(time.time() - start_time, 2),
        "data": results
    }
