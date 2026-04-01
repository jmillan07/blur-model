#!/usr/bin/env python3
"""
Muestrea un vídeo, detecta rostros (clase `face`) y muestra ratios para calibrar la heurística.

Ejecutar desde la carpeta del proyecto (donde está config.py y assets/):

  python calibrate_kid_heuristic.py ruta/al/video.mp4 --stride 10 --max-frames 80

Ajusta en .env (o parámetros del endpoint) KID_FACE_HEIGHT_RATIO_THRESHOLD y
KID_FACE_AREA_RATIO_THRESHOLD hasta separar bien "cerca/pequeño" vs "grande/cerca".
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Raíz del proyecto = carpeta de este script
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from kid_heuristic import (  # noqa: E402
    bbox_face_ratios,
    clip_bbox,
    get_face_class_id,
    is_child_face_by_ratios,
)


def _percentiles(arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {}
    return {
        "min": float(arr.min()),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Calibrar umbrales heurísticos niño/adulto por tamaño de rostro")
    p.add_argument("video", type=str, help="Ruta al vídeo")
    p.add_argument("--stride", type=int, default=10, help="Procesar 1 de cada N cuadros (default 10)")
    p.add_argument("--max-frames", type=int, default=120, help="Máximo de cuadros muestreados (default 120)")
    p.add_argument("--confidence", type=float, default=None, help="Confianza YOLO (default: config)")
    p.add_argument("--csv", type=str, default="", help="Si se indica, guarda filas en este CSV")
    p.add_argument("--height-thr", type=float, default=None, help="Umbral height_ratio para vista previa")
    p.add_argument("--area-thr", type=float, default=None, help="Umbral area_ratio para vista previa")
    p.add_argument("--mode", type=str, default=None, choices=["height", "area", "both", "either"], help="Modo para vista previa")
    args = p.parse_args()

    conf = float(args.confidence if args.confidence is not None else settings.DEFAULT_CONFIDENCE)
    h_thr = float(args.height_thr if args.height_thr is not None else settings.KID_FACE_HEIGHT_RATIO_THRESHOLD)
    a_thr = float(args.area_thr if args.area_thr is not None else settings.KID_FACE_AREA_RATIO_THRESHOLD)
    mode = (args.mode or settings.KID_DECISION_MODE).lower().strip()

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"No existe el archivo: {video_path}", file=sys.stderr)
        return 1

    print(f"Cargando modelo: {settings.MODEL_PATH}")
    model = YOLO(settings.MODEL_PATH, task="detect")
    face_id = get_face_class_id(model)
    print(f"face_class_id={face_id} names={getattr(model, 'names', None)}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("No se pudo abrir el vídeo", file=sys.stderr)
        return 1

    stride = max(1, int(args.stride))
    max_frames = max(1, int(args.max_frames))

    height_ratios: list[float] = []
    area_ratios: list[float] = []
    rows: list[dict] = []
    frame_idx = 0
    sampled = 0

    f_csv = None
    w_csv = None
    if args.csv:
        f_csv = open(args.csv, "w", newline="", encoding="utf-8")
        w_csv = csv.DictWriter(
            f_csv,
            fieldnames=[
                "frame",
                "face_index",
                "height_ratio",
                "area_ratio",
                "blur_height",
                "blur_area",
                "blur_both",
                "blur_either",
            ],
        )
        w_csv.writeheader()

    try:
        while sampled < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if (frame_idx - 1) % stride != 0:
                continue

            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            results = model.predict(
                frame,
                conf=conf,
                verbose=False,
                imgsz=settings.effective_yolo_imgsz(None),
            )
            fh, fw = frame.shape[:2]
            fi = 0

            for r in results:
                boxes = getattr(r, "boxes", None)
                if boxes is None:
                    continue
                xyxy = getattr(boxes, "xyxy", None)
                clss = getattr(boxes, "cls", None)
                n = len(boxes)
                if xyxy is None or n == 0:
                    continue
                for i in range(n):
                    cls_id = None
                    try:
                        if clss is not None and len(clss) > i:
                            cls_id = int(clss[i])
                    except Exception:
                        cls_id = None
                    if face_id is not None and (cls_id is None or cls_id != face_id):
                        continue

                    x1, y1, x2, y2 = [int(c) for c in xyxy[i]]
                    x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, fw, fh)
                    hr, ar = bbox_face_ratios(fh, fw, x1, y1, x2, y2)
                    height_ratios.append(hr)
                    area_ratios.append(ar)

                    bh = is_child_face_by_ratios(hr, ar, "height", h_thr, a_thr)
                    ba = is_child_face_by_ratios(hr, ar, "area", h_thr, a_thr)
                    bb = is_child_face_by_ratios(hr, ar, "both", h_thr, a_thr)
                    be = is_child_face_by_ratios(hr, ar, "either", h_thr, a_thr)

                    row = {
                        "frame": frame_idx,
                        "face_index": fi,
                        "height_ratio": hr,
                        "area_ratio": ar,
                        "blur_height": bh,
                        "blur_area": ba,
                        "blur_both": bb,
                        "blur_either": be,
                    }
                    rows.append(row)
                    if w_csv:
                        w_csv.writerow(row)
                    fi += 1

            sampled += 1
            if sampled % 10 == 0:
                print(f"Muestreados {sampled}/{max_frames} cuadros (último frame índice {frame_idx})...")
    finally:
        cap.release()
        if f_csv:
            f_csv.close()

    h_arr = np.array(height_ratios, dtype=np.float64)
    a_arr = np.array(area_ratios, dtype=np.float64)

    print("\n--- Resumen (solo cajas clase face) ---")
    print(f"Cuadros analizados (muestra): {sampled}")
    print(f"Rostros detectados en esas muestras: {len(height_ratios)}")

    ph = _percentiles(h_arr)
    pa = _percentiles(a_arr)
    if ph:
        print("\nheight_ratio (altura_caja / altura_frame):")
        for k, v in ph.items():
            if k != "n":
                print(f"  {k}: {v:.4f}")
    if pa:
        print("\narea_ratio (area_caja / area_frame):")
        for k, v in pa.items():
            if k != "n":
                print(f"  {k}: {v:.4f}")

    print(f"\nUmbrales de vista previa: height<={h_thr:.4f}, area<={a_thr:.4f}, mode={mode}")
    if rows:
        n = len(rows)
        nh = sum(1 for r in rows if r["blur_height"])
        na = sum(1 for r in rows if r["blur_area"])
        nb = sum(1 for r in rows if r["blur_both"])
        ne = sum(1 for r in rows if r["blur_either"])
        nm = sum(1 for r in rows if is_child_face_by_ratios(r["height_ratio"], r["area_ratio"], mode, h_thr, a_thr))
        print(f"Con esos umbrales, rostros que se blurrearían (modo {mode}): {nm}/{n}")
        print(f"  (referencia) height: {nh}/{n}, area: {na}/{n}, both: {nb}/{n}, either: {ne}/{n}")

    print(
        "\nCómo afinar:\n"
        "- Si se blurrean adultos de cerca: baja KID_FACE_HEIGHT_RATIO_THRESHOLD (ej. 0.14)\n"
        "- Si no se blurrean niños lejanos: sube el umbral (ej. 0.22) o prueba kid_decision_mode=either\n"
        "- Modo 'both' reduce falsos positivos (adultos) pero puede perder algunos niños.\n"
        "Guarda valores en .env y reinicia la API, o pásalos como query params en /blur-video-children."
    )

    if args.csv:
        print(f"\nCSV escrito: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
