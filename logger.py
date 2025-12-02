import logging
import os
from logging.handlers import RotatingFileHandler
from config import settings

def setup_logger():
    """Configura el logger con archivo rotativo y consola"""
    
    # Crear carpeta de logs si no existe
    log_dir = os.path.dirname(settings.LOG_FILE)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Silenciar logs de librerías externas si está configurado
    if settings.SUPPRESS_EXTERNAL_LOGS:
        logging.getLogger("ultralytics").setLevel(logging.WARNING)
        logging.getLogger("onnxruntime").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    
    # Configurar logger
    logger = logging.getLogger("blur_api")
    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper()))
    
    # Formato de logs
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Handler para archivo con rotación (UTF-8 para soportar cualquier carácter)
    file_handler = RotatingFileHandler(
        settings.LOG_FILE,
        maxBytes=settings.LOG_MAX_BYTES,
        backupCount=settings.LOG_BACKUP_COUNT,
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Handler para consola (UTF-8 para Windows)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    # Configurar encoding UTF-8 para evitar errores en Windows
    if hasattr(console_handler.stream, 'reconfigure'):
        console_handler.stream.reconfigure(encoding='utf-8')
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logger()
