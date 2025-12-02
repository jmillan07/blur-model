from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
from ultralytics import YOLO
import numpy as np
import cv2
import io
from typing import Optional
import tempfile
import os
import uuid
import time

from config import settings
from logger import logger

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global model
    try:
        logger.info(f"Iniciando aplicacion en modo {settings.ENVIRONMENT}")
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
    title="Face & License Plate Blur API",
    description="API para ofuscar rostros y placas en imágenes usando YOLO",
    version="1.0.0",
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

def apply_obfuscation(img, results, blur_strength=settings.DEFAULT_BLUR_STRENGTH):
    """
    Aplica ofuscación (blur) a las regiones detectadas
    Esta es tu función original adaptada
    """
    # Iterar sobre los resultados detectados
    for r in results:
        boxes = r.boxes  # Obtener bounding boxes
        for box in boxes:
            # Obtener coordenadas (formato xyxy)
            x1, y1, x2, y2 = [int(coord) for coord in box.xyxy[0]]
            
            # Aplicar blur a la región detectada
            roi = img[y1:y2, x1:x2]
            if roi.shape[0] > 0 and roi.shape[1] > 0:
                blurred_roi = cv2.GaussianBlur(roi, (blur_strength, blur_strength), 0)
                img[y1:y2, x1:x2] = blurred_roi
    
    return img

@app.post("/blur")
async def blur_image(
    file: UploadFile = File(...),
    blur_strength: Optional[int] = settings.DEFAULT_BLUR_STRENGTH,
    confidence: Optional[float] = settings.DEFAULT_CONFIDENCE,
    format: Optional[str] = "jpeg"
):
    """
    Ofusca rostros y placas en la imagen subida
    
    - **file**: Imagen a procesar (JPEG, PNG)
    - **blur_strength**: Intensidad del blur (default: 99, debe ser impar)
    - **confidence**: Confianza mínima para detección (default: 0.25)
    - **format**: Formato de salida (jpeg, png)
    """
    # Generar UUID único para esta transacción
    transaction_id = str(uuid.uuid4())
    start_time = time.time()
    
    logger.info(f"[{transaction_id}] Iniciando procesamiento - archivo: {file.filename}, blur: {blur_strength}, conf: {confidence}")
    
    if model is None:
        logger.error(f"[{transaction_id}] Modelo no cargado")
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    # Asegurar que blur_strength sea impar
    blur_strength = int(blur_strength)
    if blur_strength % 2 == 0:
        blur_strength += 1
    
    try:
        # Leer imagen
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            logger.error(f"[{transaction_id}] No se pudo decodificar la imagen: {file.filename}")
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")
        
        # Guardar temporalmente para YOLO (requiere path)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            tmp_path = tmp_file.name
            cv2.imwrite(tmp_path, img)
        
        try:
            # Hacer predicción con YOLO
            results = model.predict(tmp_path, conf=confidence, verbose=False)
            
            # Contar detecciones
            detections = sum(len(r.boxes) for r in results)
            logger.info(f"[{transaction_id}] Detecciones encontradas: {detections}")
            
            # Aplicar ofuscación (tu función original)
            img = apply_obfuscation(img, results, blur_strength)
            
        finally:
            # Limpiar archivo temporal
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        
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

if __name__ == "__main__":
    import uvicorn
    logger.info(f"Iniciando servidor en {settings.HOST}:{settings.PORT}")
    uvicorn.run(
        app, 
        host=settings.HOST, 
        port=settings.PORT,
        log_config=None  # Usar nuestro logger personalizado
    )
