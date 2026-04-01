from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Optional
import os

class Settings(BaseSettings):
    # Pydantic v2 config: cargar .env y no romper por variables extra
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True, extra="ignore")

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 9000
    ENVIRONMENT: str = "development"
    
    # Por defecto: YOLO face .pt (WIDERFACE). Ejecutá `python download_face_model.py` si no está el archivo.
    # Alternativa: assets/models/blur_best.onnx (640 fijo; peor en caras pequeñas).
    MODEL_PATH: str = "assets/models/yolov8n-face-derronqi.pt"
    DEFAULT_BLUR_STRENGTH: int = 99
    # Un poco más bajo que 0.25 recupera caras pequeñas / baja confianza del ONNX (algo más de falsos positivos).
    # Inferencia YOLO: más bajo = más cajas en niños lejos / baja confianza (algo más de ruido).
    DEFAULT_CONFIDENCE: float = 0.16

    # YOLO: tamaño de inferencia deseado (.pt puede usar valores altos; ver YOLO_ONNX_MAX_IMGSZ).
    YOLO_VIDEO_IMGSZ: int = 960
    # ONNX exportado con entrada fija (p. ej. blur_best.onnx = 640). Si pides imgsz mayor, se recorta a esto.
    YOLO_ONNX_MAX_IMGSZ: int = 640
    # NMS: un poco más alto conserva cajas cercanas (niños juntos / multitud).
    YOLO_VIDEO_IOU: float = 0.50
    YOLO_VIDEO_MAX_DET: int = 200

    # Video (POST /blur-video, /blur-video-children). Grabaciones escolares 1h suelen >500 MB.
    VIDEO_MAX_FILE_MB: int = 4096
    # Máx. duración a procesar en una petición si NO usas process_max_seconds (vídeo completo).
    VIDEO_MAX_DURATION_SEC: float = 3600.0
    # Máx. duración del archivo fuente (metadatos). Evita subidas enormes aunque solo proceses un clip.
    VIDEO_MAX_SOURCE_DURATION_SEC: float = 7200.0
    VIDEO_ALLOWED_EXTENSIONS: str = ".mp4,.avi,.mov,.mkv,.webm"
    # Cada N cuadros escribe progreso en log (0 = desactivado). Útil en vídeos largos en CPU.
    VIDEO_PROGRESS_LOG_EVERY_FRAMES: int = 200

    # Niños vs adultos (heurística por tamaño del rostro en el frame; no es edad real).
    # height: blur si altura_caja / altura_frame <= umbral
    # area: blur si area_caja / area_frame <= umbral
    # both: deben cumplirse height Y area (más estricto)
    # either: basta height O area (más sensible a niños; adultos lejos pueden pasar como niño)
    # all_faces: blurrea TODA detección clase face (útil si la heurística falla; también adultos).
    # either: más caras lejanas / pequeñas pasan como "niño" (mejor recall; vigilar adultos lejos).
    KID_DECISION_MODE: str = "either"
    KID_FACE_HEIGHT_RATIO_THRESHOLD: float = 0.22
    KID_FACE_AREA_RATIO_THRESHOLD: float = 0.028
    KID_LENIENT_RATIO_MULT: float = 1.20

    # Clase / tutor al frente: suele ser la cara más grande en el cuadro. No blurrear esas N cajas
    # si hay al menos MIN caras (evita quitar el único niño en plano).
    KID_EXCLUDE_N_LARGEST_FACES: int = 2
    KID_EXCLUDE_LARGEST_MIN_FACE_COUNT: int = 2

    # Anti-falsos positivos:
    # - solo blurrear detecciones con conf >= este umbral.
    #   Ojo: si es muy alto, se pierden niños al fondo. Ajuste balanceado:
    # Más bajo = más detecciones débiles (niños al fondo); sube falsos positivos.
    KID_MIN_FACE_CONFIDENCE: float = 0.16
    # - NO blurrear "caras grandes" (típicamente adultos cerca / tutor). Se evalúa por ratios vs frame.
    #   Si height_ratio >= umbral O area_ratio >= umbral => se trata como adulto (no blur).
    KID_ADULT_MIN_FACE_HEIGHT_RATIO: float = 0.24
    KID_ADULT_MIN_FACE_AREA_RATIO: float = 0.040
    # - Si un track fue "adulto" alguna vez, recordarlo temporalmente para no blurrear por fluctuaciones.
    KID_ADULT_PERSIST_ENABLED: bool = True
    # - Tutor/adulto por "ranking" (robusto cuando el tutor está lejos y su cara se ve pequeña):
    #   En cada cuadro, marcar como candidato a adulto a las TOP-K caras más grandes (si hay >= MIN caras).
    #   Si un track acumula suficientes hits como top-K, se trata como adulto y jamás se blurrea.
    KID_ADULT_TOPK_ENABLED: bool = True
    # Solo la cara MÁS grande por cuadro puede ser “candidata tutor” (evita marcar al 2.º niño como adulto).
    KID_ADULT_TOPK_PER_FRAME: int = 1
    KID_ADULT_TOPK_MIN_FACE_COUNT: int = 2
    KID_ADULT_TOPK_MIN_HITS: int = 8
    # Regla relativa al adulto de referencia del cuadro:
    # Si una cara es "casi tan grande" como el adulto (top-1 por área), se considera adulto.
    # Valores más bajos = más estricto (menos adultos blurreados).
    KID_REL_MAX_AREA_TO_ADULT: float = 0.42
    KID_REL_MAX_HEIGHT_TO_ADULT: float = 0.68
    # Desactivado por defecto: niños sentados y quietos parecían “posters” y dejaban de blurrearse.
    # Si tenés falsos positivos en carteles, poné True y subí KID_STATIC_MIN_FRAMES.
    KID_STATIC_SUPPRESS_ENABLED: bool = False
    KID_STATIC_MOVE_PX: int = 4
    KID_STATIC_MIN_FRAMES: int = 120

    # Visual: encoger un poco la caja antes de blur (reduce “cuadro” grande alrededor del rostro).
    # Valor típico 0.06–0.12 (por lado). 0 = sin encoger.
    # Antes del blur: expande la caja (barbilla / cabeza baja / caja estrecha).
    KID_BLUR_PRE_EXPAND_RATIO: float = 0.14
    # Sobre la caja ya expandida: estira solo hacia abajo (barbilla / cabeza inclinada).
    KID_BLUR_PRE_EXPAND_DOWN_EXTRA_RATIO: float = 0.10
    # Solo eje X: monturas de lentes suelen quedar fuera de la caja "cara" del detector.
    KID_BLUR_PRE_EXPAND_LATERAL_RATIO: float = 0.14
    KID_BLUR_SHRINK_RATIO: float = 0.04
    # Pasadas de Gaussian (2 = blur más fuerte e ilegible).
    KID_BLUR_PASSES: int = 2

    # Vídeo: memoria temporal para evitar "parpadeos" (1–2 cuadros sin detección o cabeza en movimiento)
    KID_TEMPORAL_ENABLED: bool = True
    # Mantiene blur durante caídas cortas de detección.
    KID_TEMPORAL_TTL_FRAMES: int = 48
    KID_TEMPORAL_EXPAND_RATIO: float = 0.68
    KID_TEMPORAL_STICKY_IOU: float = 0.045
    KID_TEMPORAL_GHOST_MATCH_IOU: float = 0.028
    KID_TEMPORAL_MAX_GHOSTS: int = 96
    KID_TEMPORAL_GHOST_MAX_MISS_FRAMES: int = 14
    
    # CORS
    CORS_ORIGINS: str = "*"
    
    # Logs
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/app.log"
    LOG_MAX_BYTES: int = 10485760  # 10MB
    LOG_BACKUP_COUNT: int = 5
    SUPPRESS_EXTERNAL_LOGS: bool = True
    
    @property
    def cors_origins_list(self) -> List[str]:
        """Convierte CORS_ORIGINS en lista"""
        if self.CORS_ORIGINS == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

    @property
    def video_max_file_bytes(self) -> int:
        return int(self.VIDEO_MAX_FILE_MB) * 1024 * 1024

    @property
    def video_allowed_ext_set(self) -> set:
        return {e.strip().lower() for e in self.VIDEO_ALLOWED_EXTENSIONS.split(",") if e.strip()}

    def effective_yolo_imgsz(self, requested: Optional[int] = None) -> int:
        """imgsz seguro para el modelo actual (ONNX fijo vs .pt redimensionable)."""
        sz = int(requested) if requested is not None else int(self.YOLO_VIDEO_IMGSZ)
        sz = max(320, min(sz, 1920))
        if Path(self.MODEL_PATH).suffix.lower() == ".onnx":
            cap = max(320, int(self.YOLO_ONNX_MAX_IMGSZ))
            sz = min(sz, cap)
        return sz


settings = Settings()
