"""
Descarga opcional: YOLOv8 face .pt (WIDERFACE) para usar con MODEL_PATH en .env.

El ONNX precompilado yolov8n-face-derronqi.onnx de clibdev suele fallar con Ultralytics 8.4+
(confianzas y cajas incoherentes). El modelo por defecto del proyecto es blur_best.onnx.

Ejecutar desde la carpeta del proyecto:
  python download_face_model.py
Luego en .env: MODEL_PATH=assets/models/yolov8n-face-derronqi.pt
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "assets" / "models" / "yolov8n-face-derronqi.pt"
URL = (
    "https://github.com/clibdev/yolov8-face/releases/download/1.0.0/"
    "yolov8n-face-derronqi.pt"
)
MIN_BYTES = 5_000_000


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.is_file() and DEST.stat().st_size >= MIN_BYTES:
        print(f"Ya existe: {DEST} ({DEST.stat().st_size} bytes). No se vuelve a descargar.")
        return 0
    print(f"Descargando modelo a {DEST} ...")
    try:
        urllib.request.urlretrieve(URL, DEST)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        print(f"Descarga manual: {URL}", file=sys.stderr)
        return 1
    if not DEST.is_file() or DEST.stat().st_size < MIN_BYTES:
        print("Archivo incompleto o vacío.", file=sys.stderr)
        return 1
    print(f"OK: {DEST} ({DEST.stat().st_size} bytes)")
    print("Añade en .env: MODEL_PATH=assets/models/yolov8n-face-derronqi.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
