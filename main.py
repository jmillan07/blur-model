from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from starlette.background import BackgroundTask
from contextlib import asynccontextmanager
from functools import partial
from ultralytics import YOLO
import numpy as np
import cv2
import io
from typing import Optional
import tempfile
import os
import uuid
import time
import asyncio
from pathlib import Path

from config import settings
from logger import logger
from kid_heuristic import apply_obfuscation_children_only, get_face_class_id

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global model
    try:
        logger.info(f"Iniciando aplicacion en modo {settings.ENVIRONMENT}")
        model_path = Path(settings.MODEL_PATH)
        if not model_path.is_file():
            logger.error(
                f"No se encuentra el modelo: {model_path.resolve()}. "
                f"Coloca blur_best.onnx en assets/models/ o define MODEL_PATH en .env"
            )
            raise FileNotFoundError(str(model_path.resolve()))
        # Cargar modelo con task explícito para evitar warnings
        model = YOLO(settings.MODEL_PATH, task='detect')
        logger.info(f"Modelo cargado exitosamente: {settings.MODEL_PATH}")
    except Exception as e:
        logger.error(f"Error cargando modelo: {e}")
        raise
    yield
    # Shutdown
    logger.info("Cerrando aplicacion")
    model = None

app = FastAPI(
    title="Face blur API (niños por heurística)",
    description=(
        "API para ofuscar rostros en imagen y vídeo (clase face; placas no se ofuscan). "
        "POST /blur-video-children usa heurística de tamaño (aprox. niños) y memoria temporal."
    ),
    version="2.0.0",
    lifespan=lifespan
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    logger.info("Health check solicitado")
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "environment": settings.ENVIRONMENT
    }

def _gaussian_blur_roi(img, x1: int, y1: int, x2: int, y2: int, blur_strength: int) -> None:
    """Blur gaussiano con tamaño de kernel acotado al ROI (evita fallos de OpenCV con k > tamaño)."""
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    roi_h, roi_w = roi.shape[:2]
    max_k = min(int(blur_strength), int(((min(roi_h, roi_w) // 2) * 2) + 1))
    if max_k < 1:
        return
    if max_k % 2 == 0:
        max_k -= 1
    if max_k < 1:
        return
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (max_k, max_k), 0)


def apply_obfuscation(
    img,
    results,
    blur_strength: int = settings.DEFAULT_BLUR_STRENGTH,
    yolo_model=None,
):
    """
    Aplica blur solo a cajas de clase `face` cuando el modelo tiene varias claves (p. ej. placa).
    Modelo de una sola clase: todas las cajas son rostro.
    """
    face_cid = get_face_class_id(yolo_model) if yolo_model is not None else None
    for r in results:
        boxes = r.boxes
        for box in boxes:
            if face_cid is not None:
                try:
                    cid = int(box.cls[0])
                except (TypeError, ValueError, IndexError):
                    cid = None
                if cid is None or cid != face_cid:
                    continue
            x1, y1, x2, y2 = [int(coord) for coord in box.xyxy[0]]
            _gaussian_blur_roi(img, x1, y1, x2, y2, blur_strength)
    return img


def _normalize_blur_strength(blur_strength: int) -> int:
    blur_strength = int(blur_strength)
    if blur_strength % 2 == 0:
        blur_strength += 1
    return blur_strength


def _remove_paths(*paths: str) -> None:
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.unlink(p)
            except OSError:
                pass


def _log_video_progress(
    transaction_id: str,
    label: str,
    frame_count: int,
    frame_total_meta: int,
    start_wall: float,
    effective_frame_total: Optional[int] = None,
) -> None:
    interval = int(getattr(settings, "VIDEO_PROGRESS_LOG_EVERY_FRAMES", 0) or 0)
    if interval <= 0 or frame_count <= 0 or frame_count % interval != 0:
        return
    elapsed = time.time() - start_wall
    total_ref = (
        effective_frame_total
        if effective_frame_total is not None and effective_frame_total > 0
        else frame_total_meta
    )
    if total_ref > 0:
        pct = 100.0 * frame_count / float(total_ref)
        eta = elapsed * (float(total_ref) / float(frame_count) - 1.0) if frame_count > 0 else 0.0
        logger.info(
            f"[{transaction_id}] {label}: cuadro {frame_count}/{total_ref} "
            f"({pct:.1f}%), transcurrido {elapsed:.0f}s, ETA aprox {max(eta, 0):.0f}s"
        )
    else:
        logger.info(
            f"[{transaction_id}] {label}: cuadro {frame_count}, transcurrido {elapsed:.0f}s "
            f"(total de cuadros desconocido en metadatos)"
        )


def _validate_video_duration_policy(
    duration_est: float,
    frame_total_meta: int,
    fps: float,
    process_max_seconds: Optional[float],
) -> None:
    """Reglas de duración: archivo fuente vs. cuánto se va a procesar."""
    src_max = float(getattr(settings, "VIDEO_MAX_SOURCE_DURATION_SEC", 7200.0))
    if duration_est > 0 and duration_est > src_max:
        raise ValueError(
            f"Duración del archivo ({duration_est:.1f}s) supera VIDEO_MAX_SOURCE_DURATION_SEC ({src_max}s)"
        )

    if process_max_seconds is not None:
        pm = float(process_max_seconds)
        if pm <= 0:
            raise ValueError("process_max_seconds debe ser mayor que 0")
        if pm > float(settings.VIDEO_MAX_DURATION_SEC):
            raise ValueError(
                f"process_max_seconds ({pm}s) supera VIDEO_MAX_DURATION_SEC ({settings.VIDEO_MAX_DURATION_SEC}s)"
            )
        return

    if duration_est > float(settings.VIDEO_MAX_DURATION_SEC):
        raise ValueError(
            f"Duración estimada ({duration_est:.1f}s) supera VIDEO_MAX_DURATION_SEC "
            f"({settings.VIDEO_MAX_DURATION_SEC}s). "
            f"Usa process_max_seconds (ej. 300) para probar solo los primeros minutos."
        )


def _effective_frame_total_for_progress(
    frame_total_meta: int,
    fps: float,
    process_max_seconds: Optional[float],
) -> Optional[int]:
    if process_max_seconds is None:
        return None
    cap = max(1, int(float(process_max_seconds) * float(fps)))
    if frame_total_meta > 0:
        return min(cap, frame_total_meta)
    return cap


def _yolo_predict_frame(frame, confidence: float, imgsz: Optional[int] = None):
    """Inferencia YOLO en un cuadro de vídeo (imgsz/iou/max_det afinables por config)."""
    sz = settings.effective_yolo_imgsz(imgsz)
    return model.predict(
        frame,
        conf=float(confidence),
        verbose=False,
        imgsz=sz,
        iou=float(settings.YOLO_VIDEO_IOU),
        max_det=int(settings.YOLO_VIDEO_MAX_DET),
    )


def blur_video_sync(
    input_path: str,
    output_path: str,
    blur_strength: int,
    confidence: float,
    transaction_id: str,
    process_max_seconds: Optional[float] = None,
) -> dict:
    """
    Procesa vídeo cuadro a cuadro. No conserva pista de audio (solo vídeo OpenCV).
    """
    global model
    if model is None:
        raise RuntimeError("Modelo no cargado")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el vídeo")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    frame_total_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_est = (frame_total_meta / fps) if frame_total_meta > 0 else 0.0
    try:
        _validate_video_duration_policy(duration_est, frame_total_meta, fps, process_max_seconds)
    except ValueError:
        cap.release()
        raise

    eff_ft = _effective_frame_total_for_progress(frame_total_meta, fps, process_max_seconds)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("No se pudo crear el vídeo de salida (codec/archivo)")

    frame_count = 0
    total_detections = 0
    wall_start = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            results = _yolo_predict_frame(frame, confidence)
            nd = sum(len(r.boxes) for r in results)
            total_detections += nd
            frame = apply_obfuscation(frame, results, blur_strength, yolo_model=model)
            writer.write(frame)
            _log_video_progress(
                transaction_id, "Vídeo", frame_count, frame_total_meta, wall_start, eff_ft
            )

            if process_max_seconds is not None and (frame_count / fps) >= float(process_max_seconds):
                break

            if frame_count % max(int(fps * 5), 1) == 0:
                elapsed_sec = frame_count / fps
                limit_sec = (
                    float(process_max_seconds)
                    if process_max_seconds is not None
                    else float(settings.VIDEO_MAX_DURATION_SEC)
                )
                if elapsed_sec > limit_sec:
                    raise ValueError(
                        f"Duración procesada supera el límite ({limit_sec}s)"
                    )
    finally:
        cap.release()
        writer.release()

    if frame_count == 0:
        raise ValueError("El vídeo no tiene cuadros legibles")

    proc_sec = frame_count / float(fps)
    logger.info(
        f"[{transaction_id}] Vídeo: {frame_count} cuadros (~{proc_sec:.1f}s de vídeo), "
        f"detecciones acumuladas (suma por cuadro): {total_detections}"
    )
    return {
        "frame_count": frame_count,
        "total_detections": total_detections,
        "fps": fps,
        "processed_duration_sec": proc_sec,
    }


def blur_video_sync_children_only(
    input_path: str,
    output_path: str,
    blur_strength: int,
    confidence: float,
    transaction_id: str,
    decision_mode: str,
    height_ratio_thr: float,
    area_ratio_thr: float,
    process_max_seconds: Optional[float] = None,
    lenient_ratio_mult: float = 1.0,
    yolo_imgsz: Optional[int] = None,
    exclude_n_largest_faces: Optional[int] = None,
    exclude_largest_min_face_count: Optional[int] = None,
) -> dict:
    """
    Procesa vídeo cuadro a cuadro y blurrea SOLO rostros clasificados heuristicamente como "niño".

    Nota: heuristica basada en tamaño del rostro. Para edad real se necesita un modelo extra.
    """
    global model
    if model is None:
        raise RuntimeError("Modelo no cargado")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el vídeo")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    frame_total_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_est = (frame_total_meta / fps) if frame_total_meta > 0 else 0.0
    try:
        _validate_video_duration_policy(duration_est, frame_total_meta, fps, process_max_seconds)
    except ValueError:
        cap.release()
        raise

    eff_ft = _effective_frame_total_for_progress(frame_total_meta, fps, process_max_seconds)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("No se pudo crear el vídeo de salida (codec/archivo)")

    frame_count = 0
    total_detections = 0  # detecciones totales (no solo caras)
    total_faces = 0
    kid_faces = 0
    wall_start = time.time()
    kid_temporal_state: Optional[dict] = (
        {} if getattr(settings, "KID_TEMPORAL_ENABLED", True) else None
    )
    ex_n = (
        int(exclude_n_largest_faces)
        if exclude_n_largest_faces is not None
        else int(getattr(settings, "KID_EXCLUDE_N_LARGEST_FACES", 0))
    )
    ex_min = (
        int(exclude_largest_min_face_count)
        if exclude_largest_min_face_count is not None
        else int(getattr(settings, "KID_EXCLUDE_LARGEST_MIN_FACE_COUNT", 2))
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            results = _yolo_predict_frame(frame, confidence, imgsz=yolo_imgsz)
            nd = sum(len(r.boxes) for r in results)
            total_detections += nd

            stats = apply_obfuscation_children_only(
                frame,
                results,
                model,
                blur_strength,
                decision_mode=decision_mode,
                height_ratio_thr=height_ratio_thr,
                area_ratio_thr=area_ratio_thr,
                lenient_ratio_mult=lenient_ratio_mult,
                temporal_state=kid_temporal_state,
                exclude_n_largest_faces=ex_n,
                exclude_largest_min_face_count=ex_min,
            )
            frame = stats["img"]
            total_faces += int(stats.get("total_faces", 0))
            kid_faces += int(stats.get("kid_faces", 0))

            writer.write(frame)
            _log_video_progress(
                transaction_id,
                "Vídeo (children)",
                frame_count,
                frame_total_meta,
                wall_start,
                eff_ft,
            )

            if process_max_seconds is not None and (frame_count / fps) >= float(process_max_seconds):
                break

            if frame_count % max(int(fps * 5), 1) == 0:
                elapsed_sec = frame_count / fps
                limit_sec = (
                    float(process_max_seconds)
                    if process_max_seconds is not None
                    else float(settings.VIDEO_MAX_DURATION_SEC)
                )
                if elapsed_sec > limit_sec:
                    raise ValueError(
                        f"Duración procesada supera el límite ({limit_sec}s)"
                    )
    finally:
        cap.release()
        writer.release()

    if frame_count == 0:
        raise ValueError("El vídeo no tiene cuadros legibles")

    proc_sec = frame_count / float(fps)
    logger.info(
        f"[{transaction_id}] Vídeo (solo niños): {frame_count} cuadros (~{proc_sec:.1f}s), "
        f"det_total={total_detections}, caras={total_faces}, caras_niño={kid_faces}"
    )

    return {
        "frame_count": frame_count,
        "total_detections": total_detections,
        "total_faces": total_faces,
        "kid_faces": kid_faces,
        "fps": fps,
        "processed_duration_sec": proc_sec,
    }


@app.post("/blur")
async def blur_image(
    file: UploadFile = File(...),
    blur_strength: Optional[int] = settings.DEFAULT_BLUR_STRENGTH,
    confidence: Optional[float] = settings.DEFAULT_CONFIDENCE,
    format: Optional[str] = "jpeg"
):
    """
    Ofusca todas las caras detectadas en la imagen subida
    
    - **file**: Imagen a procesar (JPEG, PNG)
    - **blur_strength**: Intensidad del blur (default: 99, debe ser impar)
    - **confidence**: Confianza mínima para detección (default desde config, p. ej. 0.20)
    - **format**: Formato de salida (jpeg, png)
    """
    # Generar UUID único para esta transacción
    transaction_id = str(uuid.uuid4())
    start_time = time.time()
    
    logger.info(f"[{transaction_id}] Iniciando procesamiento - archivo: {file.filename}, blur: {blur_strength}, conf: {confidence}")
    
    if model is None:
        logger.error(f"[{transaction_id}] Modelo no cargado")
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    blur_strength = _normalize_blur_strength(blur_strength)
    
    try:
        # Leer imagen
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            logger.error(f"[{transaction_id}] No se pudo decodificar la imagen: {file.filename}")
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")
        
        results = model.predict(
            img,
            conf=float(confidence),
            verbose=False,
            imgsz=settings.effective_yolo_imgsz(None),
        )
        detections = sum(len(r.boxes) for r in results)
        face_cid = get_face_class_id(model)
        face_only = 0
        for r in results:
            for box in r.boxes:
                if face_cid is None:
                    face_only += 1
                else:
                    try:
                        if int(box.cls[0]) == face_cid:
                            face_only += 1
                    except (TypeError, ValueError, IndexError):
                        pass
        logger.info(
            f"[{transaction_id}] Detecciones (todas clases): {detections}, "
            f"cajas clase face: {face_only}"
        )
        img = apply_obfuscation(img, results, blur_strength, yolo_model=model)

        # Convertir a formato de salida
        if format.lower() == "png":
            encode_param = [cv2.IMWRITE_PNG_COMPRESSION, 9]
            ext = ".png"
            media_type = "image/png"
        else:
            encode_param = [cv2.IMWRITE_JPEG_QUALITY, 90]
            ext = ".jpg"
            media_type = "image/jpeg"
        
        _, buffer = cv2.imencode(ext, img, encode_param)
        
        # Calcular tiempo de procesamiento
        processing_time = time.time() - start_time
        
        logger.info(f"[{transaction_id}] Procesamiento exitoso - tiempo: {processing_time:.2f}s, detecciones: {detections}, tamaño salida: {len(buffer)} bytes")
        
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()),
            media_type=media_type,
            headers={
                "Content-Disposition": f"attachment; filename=blurred{ext}",
                "X-Transaction-ID": transaction_id,
                "X-Processing-Time": f"{processing_time:.2f}",
                "X-Detections": str(detections)
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"[{transaction_id}] Error procesando imagen {file.filename} despues de {processing_time:.2f}s: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")


@app.post("/blur-video")
async def blur_video(
    file: UploadFile = File(...),
    blur_strength: Optional[int] = settings.DEFAULT_BLUR_STRENGTH,
    confidence: Optional[float] = settings.DEFAULT_CONFIDENCE,
    process_max_seconds: Optional[float] = None,
):
    """
    Ofusca en cada cuadro todas las caras que detecte el modelo (solo-caras).

    **Nota:** No filtra “solo niños”. Para heurística niños/adultos usa POST /blur-video-children.

    **Nota:** La salida es vídeo MP4 sin audio (OpenCV no copia la pista de sonido).

    - **file**: Vídeo (mp4, avi, mov, mkv, webm)
    - **blur_strength**: Intensidad del blur (impar; si envías par, se ajusta)
    - **confidence**: Confianza mínima por cuadro
    - **process_max_seconds**: Si se indica (ej. `300`), solo procesa los primeros 5 minutos y el MP4 de salida dura eso (pruebas sin editor).
    """
    transaction_id = str(uuid.uuid4())
    start_time = time.time()
    blur_strength = _normalize_blur_strength(blur_strength or settings.DEFAULT_BLUR_STRENGTH)

    ext = Path(file.filename or "").suffix.lower()
    if ext not in settings.video_allowed_ext_set:
        raise HTTPException(
            status_code=400,
            detail=f"Extensión no permitida: {ext or '(vacía)'}. Use: {settings.VIDEO_ALLOWED_EXTENSIONS}",
        )

    if model is None:
        logger.error(f"[{transaction_id}] Modelo no cargado")
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    contents = await file.read()
    if len(contents) > settings.video_max_file_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Archivo demasiado grande (máx. {settings.VIDEO_MAX_FILE_MB} MB)",
        )

    tmp_in = None
    tmp_out = None
    logger.info(
        f"[{transaction_id}] Iniciando vídeo - archivo: {file.filename}, "
        f"blur: {blur_strength}, conf: {confidence}, "
        f"process_max_seconds: {process_max_seconds}, bytes: {len(contents)}"
    )

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f_in:
            f_in.write(contents)
            tmp_in = f_in.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f_out:
            tmp_out = f_out.name

        loop = asyncio.get_event_loop()
        pm = float(process_max_seconds) if process_max_seconds is not None else None
        try:
            meta = await loop.run_in_executor(
                None,
                lambda: blur_video_sync(
                    tmp_in,
                    tmp_out,
                    blur_strength,
                    float(confidence),
                    transaction_id,
                    pm,
                ),
            )
        except ValueError as e:
            _remove_paths(tmp_in, tmp_out)
            logger.warning(f"[{transaction_id}] Vídeo rechazado o inválido: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            _remove_paths(tmp_in, tmp_out)
            logger.error(f"[{transaction_id}] Error procesando vídeo: {e}")
            raise HTTPException(status_code=500, detail=f"Error procesando vídeo: {str(e)}")

        _remove_paths(tmp_in)
        tmp_in = None

        processing_time = time.time() - start_time
        logger.info(
            f"[{transaction_id}] Vídeo listo - tiempo: {processing_time:.2f}s, "
            f"cuadros: {meta['frame_count']}"
        )

        def cleanup_output():
            _remove_paths(tmp_out)

        return FileResponse(
            path=tmp_out,
            media_type="video/mp4",
            filename="blurred_video.mp4",
            background=BackgroundTask(cleanup_output),
            headers={
                "X-Transaction-ID": transaction_id,
                "X-Processing-Time": f"{processing_time:.2f}",
                "X-Frame-Count": str(meta["frame_count"]),
                "X-Total-Detections": str(meta["total_detections"]),
                "X-Video-Fps": f"{meta['fps']:.3f}",
                "X-Processed-Duration-Sec": f"{meta['processed_duration_sec']:.3f}",
            },
        )
    except HTTPException:
        if tmp_in:
            _remove_paths(tmp_in)
        if tmp_out:
            _remove_paths(tmp_out)
        raise


@app.post("/blur-video-children")
async def blur_video_children_only(
    file: UploadFile = File(...),
    blur_strength: Optional[int] = settings.DEFAULT_BLUR_STRENGTH,
    confidence: Optional[float] = settings.DEFAULT_CONFIDENCE,
    kid_decision_mode: Optional[str] = settings.KID_DECISION_MODE,
    kid_height_ratio: Optional[float] = settings.KID_FACE_HEIGHT_RATIO_THRESHOLD,
    kid_area_ratio: Optional[float] = settings.KID_FACE_AREA_RATIO_THRESHOLD,
    process_max_seconds: Optional[float] = None,
    kid_lenient_ratio_mult: Optional[float] = None,
    yolo_imgsz: Optional[int] = None,
    kid_exclude_n_largest_faces: Optional[int] = None,
    kid_exclude_largest_min_face_count: Optional[int] = None,
):
    """
    Blur SOLO los rostros que la heurística trate como "niño" (tamaño del rostro en el frame).

    Parámetros `kid_*` y calibración: ejecuta `python calibrate_kid_heuristic.py tu_video.mp4`.

    - **process_max_seconds**: Ej. `300` = solo los primeros 5 minutos en el MP4 de salida (mismo archivo largo subido).
    - **kid_lenient_ratio_mult**: ≥1 amplía umbrales (más caras blurreadas; probar 1.15–1.35 si faltan niños cerca de cámara).
    - **yolo_imgsz**: Tamaño de inferencia (640, 960…). Con **MODEL_PATH** `.onnx` de entrada fija (p. ej. `blur_best.onnx`) el valor se **limita a `YOLO_ONNX_MAX_IMGSZ`** (640 por defecto); para imgsz mayor usa un modelo `.pt`.
    - **kid_decision_mode=all_faces**: blurrea todas las caras detectadas (sin heurística; incluye adultos).
    - **kid_exclude_n_largest_faces**: Por cuadro, no blurrear las N caras más grandes (p. ej. `1` = tutor); solo si hay al menos `kid_exclude_largest_min_face_count` caras.
    """
    transaction_id = str(uuid.uuid4())
    start_time = time.time()
    blur_strength = _normalize_blur_strength(blur_strength or settings.DEFAULT_BLUR_STRENGTH)

    allowed_modes = {"height", "area", "both", "either", "all_faces"}
    kid_decision_mode = (kid_decision_mode or "").lower().strip()
    if kid_decision_mode not in allowed_modes:
        raise HTTPException(status_code=400, detail=f"kid_decision_mode inválido: {kid_decision_mode}. Use: {sorted(allowed_modes)}")

    lenient_mult = float(
        kid_lenient_ratio_mult
        if kid_lenient_ratio_mult is not None
        else settings.KID_LENIENT_RATIO_MULT
    )
    if lenient_mult < 1.0:
        raise HTTPException(status_code=400, detail="kid_lenient_ratio_mult debe ser >= 1.0")

    ex_n = (
        int(kid_exclude_n_largest_faces)
        if kid_exclude_n_largest_faces is not None
        else int(settings.KID_EXCLUDE_N_LARGEST_FACES)
    )
    ex_min = (
        int(kid_exclude_largest_min_face_count)
        if kid_exclude_largest_min_face_count is not None
        else int(settings.KID_EXCLUDE_LARGEST_MIN_FACE_COUNT)
    )
    if ex_n < 0:
        raise HTTPException(status_code=400, detail="kid_exclude_n_largest_faces debe ser >= 0")
    if ex_min < 1:
        raise HTTPException(status_code=400, detail="kid_exclude_largest_min_face_count debe ser >= 1")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in settings.video_allowed_ext_set:
        raise HTTPException(
            status_code=400,
            detail=f"Extensión no permitida: {ext or '(vacía)'}. Use: {settings.VIDEO_ALLOWED_EXTENSIONS}",
        )

    if model is None:
        logger.error(f"[{transaction_id}] Modelo no cargado")
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    contents = await file.read()
    if len(contents) > settings.video_max_file_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Archivo demasiado grande (máx. {settings.VIDEO_MAX_FILE_MB} MB)",
        )

    tmp_in = None
    tmp_out = None
    imgsz_req = int(yolo_imgsz) if yolo_imgsz is not None else None
    imgsz_eff = settings.effective_yolo_imgsz(imgsz_req)
    logger.info(
        f"[{transaction_id}] Iniciando vídeo (children) - archivo: {file.filename}, "
        f"blur: {blur_strength}, conf: {confidence}, mode: {kid_decision_mode}, "
        f"lenient_mult: {lenient_mult}, yolo_imgsz: {imgsz_req} → efectivo {imgsz_eff}, "
        f"process_max_seconds: {process_max_seconds}, "
        f"exclude_n_largest: {ex_n}, exclude_min_faces: {ex_min}"
    )

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f_in:
            f_in.write(contents)
            tmp_in = f_in.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f_out:
            tmp_out = f_out.name

        loop = asyncio.get_event_loop()
        pm = float(process_max_seconds) if process_max_seconds is not None else None
        y_sz = imgsz_req
        try:
            meta = await loop.run_in_executor(
                None,
                partial(
                    blur_video_sync_children_only,
                    tmp_in,
                    tmp_out,
                    blur_strength,
                    float(confidence),
                    transaction_id,
                    kid_decision_mode,
                    float(kid_height_ratio),
                    float(kid_area_ratio),
                    pm,
                    lenient_mult,
                    y_sz,
                    ex_n,
                    ex_min,
                ),
            )
        except ValueError as e:
            _remove_paths(tmp_in, tmp_out)
            logger.warning(f"[{transaction_id}] Vídeo rechazado o inválido: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            _remove_paths(tmp_in, tmp_out)
            logger.error(f"[{transaction_id}] Error procesando vídeo (children): {e}")
            raise HTTPException(status_code=500, detail=f"Error procesando vídeo: {str(e)}")

        _remove_paths(tmp_in)
        tmp_in = None

        processing_time = time.time() - start_time
        logger.info(
            f"[{transaction_id}] Vídeo listo (children) - tiempo: {processing_time:.2f}s, "
            f"caras: {meta['total_faces']}, caras_niño: {meta['kid_faces']}"
        )

        def cleanup_output():
            _remove_paths(tmp_out)

        return FileResponse(
            path=tmp_out,
            media_type="video/mp4",
            filename="blurred_children_video.mp4",
            background=BackgroundTask(cleanup_output),
            headers={
                "X-Transaction-ID": transaction_id,
                "X-Processing-Time": f"{processing_time:.2f}",
                "X-Frame-Count": str(meta["frame_count"]),
                "X-Total-Detections": str(meta["total_detections"]),
                "X-Face-Detections": str(meta["total_faces"]),
                "X-Kid-Face-Detections": str(meta["kid_faces"]),
                "X-Kid-Decision-Mode": kid_decision_mode,
                "X-Processed-Duration-Sec": f"{meta['processed_duration_sec']:.3f}",
            },
        )
    except HTTPException:
        if tmp_in:
            _remove_paths(tmp_in)
        if tmp_out:
            _remove_paths(tmp_out)
        raise


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Iniciando servidor en {settings.HOST}:{settings.PORT}")
    uvicorn.run(
        app, 
        host=settings.HOST, 
        port=settings.PORT,
        log_config=None  # Usar nuestro logger personalizado
    )
