# Blur API | Ofuscación de Rostros y Placas

API REST para ofuscar rostros y placas de vehículos en imágenes usando YOLOv8.

- Usa librería ultralytics
- Más simple y confiable
- Recomendada para producción


## Inicio Rápido

Edita `.env` según tus necesidades (puerto, CORS, logs, etc.)

### Local (Windows)
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### Local (Linux/Mac)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

La API estará disponible en `http://localhost:8000`

Documentación interactiva: `http://localhost:8000/docs`


### Docker
```bash
docker build -t blur-api .
docker run -p 8000:8000 blur-api
```


## Endpoints

### POST /blur
Ofusca rostros y placas en una imagen.

**Parámetros:**
- `file`: Imagen (multipart/form-data)
- `blur_strength`: Intensidad del blur (**opcional** | default: 99, debe ser impar)
- `confidence`: Confianza mínima para detección (**opcional** | default: 0.25)
- `format`: Formato de salida - jpeg o png (**opcional** | default: jpeg)

**Headers de Respuesta:**
- `X-Transaction-ID`: UUID único para rastrear la transacción en logs
- `X-Processing-Time`: Tiempo de procesamiento en segundos
- `X-Detections`: Número de detecciones (rostros/placas) encontradas


### GET /health
Verifica el estado del servicio.

### GET /docs
Documentación interactiva (Swagger UI).

## Estructura de Carpetas

```
.
├── assets/models/     # Modelos YOLO
├── logs/              # Logs de la aplicación
├── config.py          # Configuración centralizada
├── logger.py          # Sistema de logging
├── main.py            # API principal
├── .env               # Variables de entorno
```

## Logs

Niveles de log disponibles: DEBUG, INFO, WARNING, ERROR, CRITICAL

### Rastreo de Transacciones

Cada petición a `/blur` genera un UUID único que aparece en:
- Todos los logs relacionados con esa transacción: `[uuid] mensaje`
- Header de respuesta `X-Transaction-ID`

Ejemplo de logs:
```
2024-11-11 10:30:15 - blur_api - INFO - [a1b2c3d4-...] Iniciando procesamiento - archivo: foto.jpg
2024-11-11 10:30:16 - blur_api - INFO - [a1b2c3d4-...] Detecciones encontradas: 3
2024-11-11 10:30:17 - blur_api - INFO - [a1b2c3d4-...] Procesamiento exitoso - tiempo: 1.85s
```

Esto facilita el debugging en ambientes de alto tráfico.
