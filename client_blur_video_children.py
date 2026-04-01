"""
Cliente HTTP: sube un vídeo a /blur-video-children y guarda el MP4 (ej. solo primeros 5 min).

El venv está en la carpeta PADRE del proyecto: algoritmo_Blur\\venv (no uses .\\.venv aquí).

PowerShell (desde mingafix-blur-model el venv es ..\\venv, no .venv):
  1) Terminal A:
       cd "…\\algoritmo_Blur\\mingafix-blur-model"
       ..\\venv\\Scripts\\Activate.ps1
       python main.py

  2) Terminal B: mismo cd + Activate.ps1, luego:
       python client_blur_video_children.py

Edita VIDEO_PATH abajo si tu archivo está en otra ruta.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

# --- Configura aquí ---
# API_URL = "http://127.0.0.1:8000"
API_URL = "http://127.0.0.1:9000"
VIDEO_PATH = Path(
    r"C:\Users\jmill\Downloads\C.Escolar Organización de Estados Iberoamericanos_ch1_main_20260302090000_20260302100000__Inglés__Licda._Patricia_Álvarez_1885095.mp4"
)
# Se guarda en la carpeta del proyecto (donde corrés el script), con ruta absoluta al finalizar.
OUT_PATH = Path("salida_blur_escolar_ingles_patricia_alvarez.mp4")
PROCESS_MAX_SECONDS = 300  # 5 minutos; pon None en PARAMS abajo si querés procesar todo el archivo (lento en CPU)

# Con MODEL_PATH .pt + YOLO_VIDEO_IMGSZ=960 en .env, usar yolo_imgsz 960 en la petición.
PARAMS = {
    "blur_strength": 99,
    "confidence": 0.16,
    "kid_decision_mode": "either",
    "kid_height_ratio": 0.22,
    "kid_area_ratio": 0.028,
    "kid_lenient_ratio_mult": 1.20,
    "kid_exclude_n_largest_faces": 2,
    "kid_exclude_largest_min_face_count": 2,
    "yolo_imgsz": 960,
    "process_max_seconds": PROCESS_MAX_SECONDS,
}

# Tiempo máximo de espera del POST (segundos). 5 min de vídeo en CPU puede tardar mucho.
REQUEST_TIMEOUT_SEC = 4 * 60 * 60  # 4 horas


def main() -> int:
    if not VIDEO_PATH.is_file():
        print(f"No existe el vídeo: {VIDEO_PATH}", file=sys.stderr)
        return 1

    base = API_URL.rstrip("/")
    try:
        h = requests.get(f"{base}/health", timeout=15)
        h.raise_for_status()
        print("Health:", h.json())
    except requests.RequestException as e:
        print(f"No puedo conectar al API en {base}. ¿Corriste 'python main.py' en mingafix-blur-model?\n{e}", file=sys.stderr)
        return 1

    url = f"{base}/blur-video-children"
    print(f"POST {url}")
    print(f"  archivo: {VIDEO_PATH}")
    print(f"  params: {PARAMS}")

    try:
        with open(VIDEO_PATH, "rb") as f:
            files = {"file": (VIDEO_PATH.name, f, "video/mp4")}
            r = requests.post(url, params=PARAMS, files=files, timeout=REQUEST_TIMEOUT_SEC)
    except requests.RequestException as e:
        print(f"Error de red: {e}", file=sys.stderr)
        return 1

    if r.status_code != 200:
        print(f"HTTP {r.status_code}", file=sys.stderr)
        print(r.text, file=sys.stderr)
        return 1

    OUT_PATH.write_bytes(r.content)
    print(f"OK — guardado: {OUT_PATH.resolve()} ({len(r.content)} bytes)")
    for key in (
        "X-Transaction-ID",
        "X-Processing-Time",
        "X-Frame-Count",
        "X-Processed-Duration-Sec",
        "X-Face-Detections",
        "X-Kid-Face-Detections",
    ):
        if key in r.headers:
            print(f"  {key}: {r.headers[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
