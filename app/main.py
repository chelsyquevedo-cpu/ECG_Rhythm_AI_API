# ============================================================
# ECG-Rhythm AI
# main.py
# API REST para clasificación de ritmos cardíacos
# ============================================================

import json
from io import BytesIO
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from app.preprocessing import (
    BASE_DIR,
    CONFIG,
    FS,
    N_SAMPLES,
    N_LEADS,
    NOMBRES_LEADS
)

from app.inference import (
    cargar_modelo,
    predecir_ecg,
    NOMBRES,
    UMBRAL_CONFIANZA
)

# 1. CONFIGURACIÓN GENERAL

VERSION = "1.0.0"

MAX_FILE_SIZE = 5 * 1024 * 1024

METRICS_PATH = (
    BASE_DIR
    / "models"
    / "final_results.json"
)
# 2. CARGAR MODELO AL INICIAR EL SERVIDOR

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("=" * 60)
    print("STARTING ECG-RHYTHM AI API")
    print("=" * 60)

    modelo = cargar_modelo()

    app.state.model_ready = True

    print("CNN-LSTM model loaded")
    print("Parameters:", modelo.count_params())
    print("Confidence threshold:", UMBRAL_CONFIANZA)
    print("API ready")

    yield

    app.state.model_ready = False

    print("ECG-Rhythm AI API stopped")

# 3. CREAR APLICACIÓN FASTAPI

app = FastAPI(

    title="ECG-Rhythm AI API",

    description=(
        "REST API for multiclass cardiac rhythm "
        "classification using 12-lead ECG signals "
        "and a CNN-LSTM model."
    ),

    version=VERSION,

    lifespan=lifespan
)

# 4. ENDPOINT PRINCIPAL

@app.get("/", tags=["General"])
def inicio():

    return {

        "project": "ECG-Rhythm AI",

        "version": VERSION,

        "description": (
            "Deep Learning-Based Multiclass "
            "Cardiac Rhythm Classification"
        ),

        "architecture": "CNN-LSTM",

        "status": "online",

        "documentation": "/docs",

        "clinical_validation": False
    }


# 5. ESTADO DEL SERVIDOR

@app.get("/health", tags=["General"])
def health():

    modelo_listo = getattr(
        app.state,
        "model_ready",
        False
    )

    if not modelo_listo:

        raise HTTPException(
            status_code=503,
            detail="Model is not ready."
        )

    return {

        "status": "healthy",

        "model_loaded": modelo_listo,

        "api_version": VERSION
    }


# 6. INFORMACIÓN DEL MODELO

@app.get("/model/info", tags=["Model"])
def model_info():

    modelo = cargar_modelo()

    return {

        "project": CONFIG["project"],

        "architecture": CONFIG["architecture"],

        "parameters": modelo.count_params(),

        "input_shape": [
            N_SAMPLES,
            N_LEADS
        ],

        "sampling_frequency_hz": FS,

        "signal_duration_seconds": N_SAMPLES / FS,

        "number_of_leads": N_LEADS,

        "lead_names": NOMBRES_LEADS,

        "number_of_classes": len(NOMBRES),

        "classes": NOMBRES,

        "confidence_threshold": UMBRAL_CONFIANZA,

        "clinical_validation": False
    }

# 7. RESULTADOS CIENTÍFICOS DEL MODELO

@app.get("/model/metrics", tags=["Model"])
def model_metrics():

    if not METRICS_PATH.is_file():

        raise HTTPException(
            status_code=404,
            detail="Model metrics file not found."
        )

    with open(
        METRICS_PATH,
        "r",
        encoding="utf-8"
    ) as archivo:

        resultados = json.load(archivo)

    return resultados

# 8. ENDPOINT DE PREDICCIÓN ECG

@app.post("/predict", tags=["Prediction"])
def predict(

    file: UploadFile = File(...),

    sampling_frequency_hz: int = Form(...)
):

    try:

        # Validar extensión del archivo
        if not (file.filename or "").lower().endswith(".csv"):

            raise HTTPException(
                status_code=400,
                detail="Only CSV files are supported."
            )

        # Validar frecuencia de muestreo
        if sampling_frequency_hz != FS:

            raise HTTPException(
                status_code=422,
                detail=f"Expected sampling frequency: {FS} Hz."
            )

        # Leer archivo con límite de tamaño
        contenido = file.file.read(MAX_FILE_SIZE + 1)

        if len(contenido) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="File exceeds the 5 MB limit."
            )

        if not contenido:

            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        # Procesar archivo directamente en memoria
        archivo_ecg = BytesIO(contenido)

        # Ejecutar preprocesamiento e inferencia
        resultado = predecir_ecg(
            archivo_ecg,
            sampling_frequency_hz
        )

        # Respuesta final de la API
        return {

            "status": "success",

            "filename": file.filename,

            "sampling_frequency_hz": (
                sampling_frequency_hz
            ),

            "signal_duration_seconds": (
                N_SAMPLES / FS
            ),

            "number_of_leads": N_LEADS,

            **resultado,

            "disclaimer": (
                "Academic research prototype. "
                "Not clinically validated. "
                "Not intended for autonomous diagnosis."
            )
        }

    except HTTPException:

        raise

    except ValueError:

        raise HTTPException(
            status_code=422,
            detail=(
                "Invalid ECG data. Expected a numeric CSV "
                "with 5000 samples and 12 ECG leads."
            )
        ) from None

    finally:

        file.file.close()


# 9. INTERFAZ GRÁFICA

from fastapi.responses import FileResponse


@app.get("/demo", include_in_schema=False)
def interfaz_grafica():

    return FileResponse(
        BASE_DIR / "app" / "index.html",
        media_type="text/html"
    )


@app.get("/demo/performance", include_in_schema=False)
def rendimiento_interfaz():

    return CONFIG["performance"]

# 10. AUTENTICACIÓN Y GESTIÓN DEL HISTORIAL

from app.auth import router as auth_router
from app.workspace import router as workspace_router

app.include_router(auth_router)
app.include_router(workspace_router)