from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ENVIRONMENT: str = "development"
    
    # Model
    MODEL_PATH: str = "assets/models/blur_best.onnx"
    DEFAULT_BLUR_STRENGTH: int = 99
    DEFAULT_CONFIDENCE: float = 0.25
    
    # CORS
    CORS_ORIGINS: str = "*"
    
    # Logs
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/app.log"
    LOG_MAX_BYTES: int = 10485760  # 10MB
    LOG_BACKUP_COUNT: int = 5
    SUPPRESS_EXTERNAL_LOGS: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    @property
    def cors_origins_list(self) -> List[str]:
        """Convierte CORS_ORIGINS en lista"""
        if self.CORS_ORIGINS == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

settings = Settings()
