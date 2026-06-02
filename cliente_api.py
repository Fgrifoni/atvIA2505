"""
cliente_api.py — Chama a API CIFAR-10 com 20 imagens do dataset
e anota a efetividade das previsões.

Uso:
    python cliente_api.py
"""

import io
import numpy as np
import requests
from PIL import Image
from tensorflow.keras.datasets import cifar10

# ─────────────────────────────────────────────
API_URL   = "http://localhost:8000"
ENDPOINT  = f"{API_URL}/predict"
# ─────────────────────────────────────────────

CLASS_NAMES = [
    "avião", "automóvel", "pássaro", "gato", "cervo",
    "cachorro", "sapo", "cavalo", "navio", "caminhão"
]


def array_to_jpeg_bytes(img_array: np.ndarray) -> bytes:
    """Converte array numpy (32,32,3) para bytes JPEG."""
    pil_img = Image.fromarray((img_array * 255).astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG")
    return buf.getvalue()


def check_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        print(f"[OK] API online — {r.json()}")
    except Exception as e:
        print(f"[ERRO] API indisponível: {e}")
        print("       Inicie com: uvicorn main:app --reload")
        exit(1)


def main():
    check_api()

    # Carrega dataset e seleciona 2 imagens por classe (20 total)
    (_, _), (test_images, test_labels) = cifar10.load_data()
    test_images = test_images / 255.0
    test_labels = test_labels.flatten()

    selected_indices = []
    for cls in range(10):
        idxs = np.where(test_labels == cls)[0][:2]
        selected_indices.extend(idxs.tolist())

    print(f"\n{'='*62}")
    print(f"  AVALIAÇÃO — {len(selected_indices)} IMAGENS VIA API")
    print(f"{'='*62}")
    print(f"{'#':<4} {'Real':<13} {'Previsto':<13} {'Conf.':>7}  Resultado")
    print(f"{'─'*62}")

    acertos   = 0
    resultados = []

    for i, idx in enumerate(selected_indices, start=1):
        real_id   = int(test_labels[idx])
        real_nome = CLASS_NAMES[real_id]

        jpeg_bytes = array_to_jpeg_bytes(test_images[idx])

        try:
            resp = requests.post(
                ENDPOINT,
                files={"file": (f"img_{i}.jpg", jpeg_bytes, "image/jpeg")},
                timeout=15
            )
            resp.raise_for_status()
            data = resp.json()

            pred_nome  = data["predicted_class"]
            confianca  = data["confidence_percent"]
            correto    = (pred_nome == real_nome)
            status     = "✓ CORRETO" if correto else "✗ ERRADO"
            if correto:
                acertos += 1

        except Exception as e:
            pred_nome, confianca, correto, status = "ERRO", 0.0, False, f"✗ FALHA ({e})"

        print(f"{i:<4} {real_nome:<13} {pred_nome:<13} {confianca:>6.1f}%  {status}")
        resultados.append({
            "imagem": i, "real": real_nome, "previsto": pred_nome,
            "confiança_%": confianca, "correto": correto
        })

    # ── Resumo ──────────────────────────────────────────────────
    efetividade = acertos / len(selected_indices) * 100
    print(f"{'─'*62}")
    print(f"\n  ACERTOS    : {acertos}/{len(selected_indices)}")
    print(f"  ERROS      : {len(selected_indices)-acertos}/{len(selected_indices)}")
    print(f"  EFETIVIDADE: {efetividade:.1f}%\n")

    print("── Por classe ──────────────────────────────────────────")
    for cls in range(10):
        nome = CLASS_NAMES[cls]
        cls_res = [r for r in resultados if r["real"] == nome]
        cls_ok  = sum(1 for r in cls_res if r["correto"])
        print(f"  {nome:<13}: {cls_ok}/2")

    # Salva CSV
    import csv
    with open("resultado_api_20_imagens.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=resultados[0].keys())
        writer.writeheader()
        writer.writerows(resultados)
    print("\n  Relatório salvo em 'resultado_api_20_imagens.csv'")


if __name__ == "__main__":
    main()
