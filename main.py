"""
API CIFAR-10 — FastAPI
Carrega o modelo .h5 treinado e expõe endpoints para classificação de imagens.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import time

# ─────────────────────────────────────────────
# Configurações
# ─────────────────────────────────────────────
MODEL_PATH = "modelo_cifar10.h5"

CLASS_NAMES = [
    "avião", "automóvel", "pássaro", "gato", "cervo",
    "cachorro", "sapo", "cavalo", "navio", "caminhão"
]

CLASS_NAMES_EN = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ─────────────────────────────────────────────
# Inicialização
# ─────────────────────────────────────────────
app = FastAPI(
    title="CIFAR-10 Image Classifier API",
    description="API para classificação de imagens usando modelo CNN treinado no CIFAR-10.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Em produção, restrinja para o domínio do frontend
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carrega o modelo uma única vez ao iniciar o servidor
print(f"[INFO] Carregando modelo: {MODEL_PATH}")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Modelo carregado com sucesso!")
    model.summary()
except Exception as e:
    print(f"[ERRO] Falha ao carregar modelo: {e}")
    model = None


# ─────────────────────────────────────────────
# Utilitários
# ─────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Abre, redimensiona e normaliza a imagem para 32×32 RGB."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((32, 32), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)          # shape: (1, 32, 32, 3)


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/", tags=["Status"])
def root():
    """Verifica se a API está online."""
    return {
        "status": "online",
        "model_loaded": model is not None,
        "classes": CLASS_NAMES
    }


@app.get("/health", tags=["Status"])
def health():
    """Health check detalhado."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado.")
    return {
        "status": "healthy",
        "model_path": MODEL_PATH,
        "input_shape": str(model.input_shape),
        "num_classes": len(CLASS_NAMES)
    }


@app.post("/predict", tags=["Classificação"])
async def predict(file: UploadFile = File(...)):
    """
    Recebe uma imagem (JPEG/PNG) e retorna:
    - classe prevista (PT e EN)
    - confiança (%)
    - top-3 classes com probabilidades
    - tempo de inferência
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo não disponível.")

    # Valida tipo do arquivo
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail=f"Formato não suportado: {file.content_type}. Use JPEG ou PNG."
        )

    image_bytes = await file.read()

    try:
        img_array = preprocess_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Erro ao processar imagem: {e}")

    # Inferência
    t0 = time.perf_counter()
    probs = model.predict(img_array, verbose=0)[0]   # shape: (10,)
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)

    predicted_idx = int(np.argmax(probs))

    # Top-3
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [
        {
            "rank": i + 1,
            "class_pt": CLASS_NAMES[idx],
            "class_en": CLASS_NAMES_EN[idx],
            "probability": round(float(probs[idx]) * 100, 2)
        }
        for i, idx in enumerate(top3_idx)
    ]

    return JSONResponse({
        "filename": file.filename,
        "predicted_class": CLASS_NAMES[predicted_idx],
        "predicted_class_en": CLASS_NAMES_EN[predicted_idx],
        "confidence_percent": round(float(probs[predicted_idx]) * 100, 2),
        "top3": top3,
        "inference_time_ms": inference_ms
    })


@app.post("/predict/batch", tags=["Classificação"])
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Recebe até 20 imagens e retorna as previsões de cada uma.
    Útil para a avaliação das 20 imagens da atividade.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo não disponível.")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Máximo de 20 imagens por lote.")

    results = []
    for file in files:
        image_bytes = await file.read()
        try:
            img_array = preprocess_image(image_bytes)
            probs = model.predict(img_array, verbose=0)[0]
            predicted_idx = int(np.argmax(probs))
            results.append({
                "filename": file.filename,
                "predicted_class": CLASS_NAMES[predicted_idx],
                "confidence_percent": round(float(probs[predicted_idx]) * 100, 2),
                "status": "ok"
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "error",
                "detail": str(e)
            })

    acertos_possiveis = len(results)
    return JSONResponse({
        "total_images": acertos_possiveis,
        "results": results
    })


@app.get("/classes", tags=["Info"])
def list_classes():
    """Lista todas as classes do modelo."""
    return {
        "classes": [
            {"id": i, "name_pt": CLASS_NAMES[i], "name_en": CLASS_NAMES_EN[i]}
            for i in range(len(CLASS_NAMES))
        ]
    }
