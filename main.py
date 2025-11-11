from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time, os, shap, numpy as np, joblib

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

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

# =========================
# ⚙️  Global status & model
# =========================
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

# =========================
# 🏠 Root endpoint
# =========================
@app.get("/")
async def root():
    return {"message": "✅ Mentari AI FastAPI is running properly"}


# =========================
# 🧠 TRAINING PROGRESS
# =========================
@app.post("/train/xgboost")
async def train_xgboost(file: UploadFile = File(...)):
    import time, random
    time.sleep(2)

    metrics = {
        "accuracy": round(random.uniform(0.85, 0.95), 2),
        "f1_score": round(random.uniform(0.80, 0.93), 2),
        "rmse": round(random.uniform(0.10, 0.25), 2),
    }

    return {
        "status": "success",
        "message": "Model XGBoost berhasil dilatih.",
        "metrics": metrics
    }



async def run_training_process():
    global training_status
    for i in range(0, 101, 10):
        training_status["progress"] = i
        time.sleep(1)
    training_status["status"] = "done"
    training_status["progress"] = 100
    training_status["message"] = "Training selesai dan model disimpan."


@app.get("/train/progress")
async def get_training_progress():
    return training_status


# =========================
# 🤖 PREDICT (Dummy)
# =========================
class PredictRequest(BaseModel):
    nip: str
    nilai_mansoskul: float
    nilai_potensi: float
    nilai_rekam_jejak: float
    rata_kinerja: float


@app.post("/predict/xgboost")
async def predict_xgboost(data: PredictRequest):
    skor_total = (
        (0.45 * data.nilai_mansoskul) +
        (0.30 * data.nilai_potensi) +
        (0.15 * data.nilai_rekam_jejak) +
        (0.10 * data.rata_kinerja)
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


# =========================
# 🧩 EXPLAINABILITY (SHAP)
# =========================
class ExplainRequest(BaseModel):
    nilai_mansoskul: float
    nilai_potensi: float
    nilai_rekam_jejak: float
    rata_kinerja: float


@app.post("/explain/xgboost")
async def explain_xgboost(request: ExplainRequest):
    try:
        if not model or not explainer:
            raise HTTPException(status_code=500, detail="Model belum dilatih.")

        start = time.time()
        data = np.array([[request.nilai_mansoskul, request.nilai_potensi,
                          request.nilai_rekam_jejak, request.rata_kinerja]])

        shap_values = explainer.shap_values(data)
        feature_names = ["Mansoskul", "Potensi", "Rekam Jejak", "Kinerja"]

        importance = dict(zip(feature_names, shap_values[0].tolist()))
        total_influence = sum(abs(v) for v in importance.values()) or 1

        explanation = sorted([
            {
                "feature": k,
                "influence": v,
                "percentage": round(abs(v) / total_influence * 100, 2)
            }
            for k, v in importance.items()
        ], key=lambda x: -abs(x["influence"]))

        return {
            "status": "success",
            "execution_time": round(time.time() - start, 2),
            "explanation": explanation,
            "predicted_score": float(model.predict(data)[0])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train/from_query")
async def train_from_query(data: dict):
    import pandas as pd, random

    records = data.get("records", [])
    if not records:
        raise HTTPException(status_code=400, detail="Dataset kosong")

    df = pd.DataFrame(records)

    # Simulasi hasil training (karena belum training sesungguhnya)
    metrics = {
        "accuracy": round(random.uniform(0.85, 0.95), 2),
        "f1_score": round(random.uniform(0.80, 0.93), 2),
        "rmse": round(random.uniform(0.10, 0.25), 2),
    }

    print(f"✅ Training sukses — {len(df)} baris data diproses")

    return {
        "status": "success",
        "model": "XGBoost",
        "rows_used": len(df),
        "metrics": metrics,
        "message": f"Training selesai untuk {len(df)} data pegawai."
    }

@app.post("/similarity/from_query")
async def similarity_from_query(data: dict):
    import pandas as pd
    from sklearn.metrics.pairwise import cosine_similarity

    records = data.get("records", [])
    if not records:
        raise HTTPException(status_code=400, detail="Dataset kosong")

    df = pd.DataFrame(records)
    features = ["nilai_mansoskul", "nilai_potensi", "nilai_rekam_jejak", "rata_kinerja"]

    # Hanya gunakan kolom numerik yang ada
    df = df.dropna(subset=features)
    sim_matrix = cosine_similarity(df[features])

    # Buat hasil dalam bentuk pair (nip_a, nip_b, similarity)
    results = []
    nips = df["nip"].tolist()
    for i in range(len(nips)):
        for j in range(i + 1, len(nips)):
            results.append({
                "nip_a": nips[i],
                "nip_b": nips[j],
                "similarity": round(float(sim_matrix[i][j]), 4)
            })

    return {
        "status": "success",
        "rows": len(results),
        "data": results
    }

@app.post("/similarity/from_query")
async def calculate_similarity_from_query(payload: dict):
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    records = payload.get("records", [])
    if not records:
        return {"status": "error", "message": "Dataset kosong", "data": []}

    # Buat matrix fitur
    X = np.array([
        [
            r["nilai_mansoskul"],
            r["nilai_potensi"],
            r["nilai_rekam_jejak"],
            r["rata_kinerja"]
        ]
        for r in records
    ])

    nips = [r["nip"] for r in records]
    cos_sim = cosine_similarity(X)

    result = []
    for i in range(len(nips)):
        for j in range(i + 1, len(nips)):
            result.append({
                "nip_a": nips[i],
                "nip_b": nips[j],
                "similarity": round(float(cos_sim[i, j]), 4)
            })

    return {
        "status": "success",
        "message": "Cosine similarity berhasil dihitung",
        "data": result
    }
