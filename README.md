# Blur API | Rostros y blur orientado a niños (aula)

API REST para ofuscar **rostros** en imagen y vídeo con YOLO (Ultralytics).  
**Placas:** si el modelo tiene clase `license_plate`, **no** se ofusca; solo la clase `face`.

| Ruta | Uso |
|------|-----|
| **POST /blur** | Imagen: blur en **todas** las caras |
| **POST /blur-video** | Vídeo: blur en **todas** las caras |
| **POST /blur-video-children** | Vídeo: heurística “niño” por **tamaño en el frame** + **memoria temporal** entre cuadros |
| **GET /health** | Estado del servicio |

Documentación interactiva: `http://<host>:<puerto>/docs`

---

## Pila recomendada (producción aula)

Por defecto el proyecto está calibrado para:

- **Modelo:** `assets/models/yolov8n-face-derronqi.pt` (solo caras; mejor recall que ONNX fijo en caras pequeñas / lejos).
- **Inferencia vídeo:** `YOLO_VIDEO_IMGSZ=960` (el ONNX `blur_best.onnx` queda limitado a 640; con `.pt` podés subir).
- **Puerto:** `9000` (evita choque con otros servicios en 8000).

Descargar el `.pt` si no está:

```bash
python download_face_model.py
```

Copiá `.env.example` a `.env` o usá el `.env` del repo y ajustá rutas/puerto.

---

## Inicio rápido

### Windows (PowerShell)

```powershell
cd mingafix-blur-model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_face_model.py
python main.py
```

### Linux / macOS

```bash
cd mingafix-blur-model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_face_model.py
python main.py
```

API (según `.env`): p. ej. `http://127.0.0.1:9000` — Swagger: `http://127.0.0.1:9000/docs`

**Cliente de ejemplo:** `client_blur_video_children.py` (editá `VIDEO_PATH`, `API_URL`, `PARAMS`; `yolo_imgsz` debe coincidir con tu configuración, p. ej. `960`).

---

## Mover el proyecto a otro PC / respaldo

Incluí en la copia o respaldo:

1. **Código** de la carpeta `mingafix-blur-model` (sin `__pycache__` si querés algo liviano).
2. **`requirements.txt`** y este **README**.
3. **`.env`** (o recreálo desde la tabla de abajo); no subas secretos reales a git si el repo es público.
4. **Modelos** en `assets/models/`:
   - `yolov8n-face-derronqi.pt` (re-descargable con `download_face_model.py`), y/o
   - `blur_best.onnx` si usás ese camino.
5. Opcional: carpeta `venv` / `.venv` **no** hace falta copiarla; recreá entorno con `pip install -r requirements.txt`.

En la máquina nueva: mismo Python 3.10+, mismos pasos de “Inicio rápido”.

---

## Variables de entorno (`.env`)

| Variable | Rol |
|----------|-----|
| `MODEL_PATH` | Ruta al `.pt` o `.onnx` (p. ej. `assets/models/yolov8n-face-derronqi.pt`). |
| `YOLO_VIDEO_IMGSZ` | Tamaño de inferencia en vídeo (p. ej. `960`; ONNX fijo suele caparse vía `YOLO_ONNX_MAX_IMGSZ`). |
| `PORT` | Puerto del servidor (p. ej. `9000`). |
| `VIDEO_MAX_FILE_MB` | Tamaño máximo del vídeo subido (MB). Si ves **HTTP 413**, subilo (p. ej. `4096`). |
| `DEFAULT_CONFIDENCE` | Umbral YOLO global (más bajo = más cajas, más ruido). |
| `KID_*` | Heurística niños, temporal, blur (ver `config.py`). |
| `KID_BLUR_PRE_EXPAND_LATERAL_RATIO` | Extra ancho del rectángulo de blur (útil con **lentes**; ver abajo). |

Lista completa y valores por defecto: `config.py`.

---

## Lentes (gafas)

La caja de detección “cara” a veces **no cubre las monturas**; el blur quedaba solo sobre piel y los lentes seguían legibles. Se añadió expansión **solo horizontal** del ROI antes del Gaussian (`KID_BLUR_PRE_EXPAND_LATERAL_RATIO`, por defecto `0.14`). Si hiciera falta más cobertura, subí un poco ese valor en `.env` (p. ej. `0.18`); si el blur se ensancha demasiado, bajalo.

---

## Modelos

- **`blur_best.onnx`**: entrenamiento propio (face + license_plate); la API solo blurrea `face`. Entrada frecuentemente **640**; `effective_yolo_imgsz()` recorta si pedís más.
- **`yolov8n-face-derronqi.pt`**: descarga oficial vía `download_face_model.py`. El **ONNX** homónimo de terceros a menudo **falla** con Ultralytics 8.4+; preferí el `.pt`.

---

## Calibración heurística niños

```bash
python calibrate_kid_heuristic.py ruta/al/video.mp4 --stride 10 --max-frames 120
```

---

## Estructura

```
├── assets/models/           # Pesos locales (no van a git; ver abajo)
├── download_face_model.py   # Descarga yolov8n-face-derronqi.pt
├── client_blur_video_children.py
├── config.py
├── kid_heuristic.py
├── main.py
├── requirements.txt
├── .env                     # Config local (no versionar secretos)
└── logs/
```

---

## Docker

```bash
docker build -t blur-api .
docker run -p 9000:9000 -e PORT=9000 blur-api
```

(Ajustá puerto/montaje de `assets/` según tu `Dockerfile`.)

---

## Subir el proyecto a GitHub (sin secretos)

**Qué sí versionar**

- Código (`.py`), `requirements.txt`, `README.md`, `Dockerfile`, `.env.example`, `.gitignore`.
- El **entorno virtual (`venv` / `.venv`) no se sube**: cada quien crea el suyo con `pip install -r requirements.txt`.

**Qué no sube el `.gitignore` del repo**

- **`.env`** — copiá `.env.example` a `.env` en cada máquina; ahí van puertos y rutas sin publicar claves reales.
- **`venv/`, `.venv/`** — entornos Python locales.
- **`assets/models/*.pt` y `*.onnx`** — pesos grandes; quien clone ejecuta `python download_face_model.py` y/o coloca `blur_best.onnx` manualmente según `MODEL_PATH`.
- **`salida*.mp4`** — vídeos procesados de prueba.
- **`logs/`**

Pasos típicos (primera vez):

```bash
cd mingafix-blur-model
git init
git add .
git status   # revisá que NO aparezca .env ni venv ni *.pt
git commit -m "Initial commit: blur API niños"
```

En GitHub: *New repository* → sin README si ya tenés commits → luego:

```bash
git remote add origin https://github.com/TU_USUARIO/TU_REPO.git
git branch -M main
git push -u origin main
```

Si antes tenías `blur_best.onnx` trackeado y ahora está ignorado:

```bash
git rm --cached assets/models/blur_best.onnx
git commit -m "Stop tracking model weights"
```

---

## Logs

Niveles: DEBUG, INFO, WARNING, ERROR, CRITICAL. Las respuestas pueden incluir `X-Transaction-ID` para correlación en `logs/app.log`.
