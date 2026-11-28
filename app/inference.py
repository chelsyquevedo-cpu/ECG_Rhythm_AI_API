# ECG-Rhythm AI
# inference.py
# Inferencia del modelo CNN-LSTM

import json
import hashlib

import numpy as np
import tensorflow as tf

from functools import lru_cache

from app.preprocessing import (
    BASE_DIR,
    CONFIG,
    FS,
    N_SAMPLES,
    N_LEADS,
    preprocesar_ecg
)

# 1. CONFIGURACIÓN DEL MODELO

MODEL_PATH = (
    BASE_DIR
    / "models"
    / CONFIG["model_files"]["keras"]
)

NOMBRES = CONFIG["output"]["class_names"]

N_CLASSES = len(NOMBRES)

UMBRAL_CONFIANZA = CONFIG[
    "decision_policy"
]["confidence_threshold"]

REVIEW_ID = CONFIG[
    "decision_policy"
]["review_class_id"]

REVIEW_CLASS = NOMBRES[REVIEW_ID]

# 2. VERIFICAR INTEGRIDAD DEL MODELO

def verificar_modelo():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    hash_actual = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    hash_original = CONFIG["keras_sha256"]

    if hash_actual != hash_original:

        raise RuntimeError(
            "Model integrity verification failed."
        )

    return True

# 3. CARGAR MODELO CNN-LSTM

@lru_cache(maxsize=1)
def cargar_modelo():

    verificar_modelo()

    modelo = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    # Verificar dimensiones de entrada
    if tuple(modelo.input_shape[1:]) != (
        N_SAMPLES,
        N_LEADS
    ):

        raise RuntimeError(
            "Invalid model input shape."
        )

    # Verificar dimensiones de salida
    if modelo.output_shape[-1] != N_CLASSES:

        raise RuntimeError(
            "Invalid number of output classes."
        )

    return modelo

# 4. MECANISMO DE REVISIÓN

def aplicar_umbral(probabilidades):

    prediccion_id = int(
        np.argmax(probabilidades)
    )

    clase_predicha = NOMBRES[prediccion_id]

    confianza = float(
        probabilidades[prediccion_id]
    )

    # Caso 1: El modelo predice REVIEW
    if prediccion_id == REVIEW_ID:

        clase_final = REVIEW_CLASS

        requiere_revision = True

        motivo_revision = "Model predicted REVIEW"

    # Caso 2: Confianza inferior al umbral
    elif confianza < UMBRAL_CONFIANZA:

        clase_final = REVIEW_CLASS

        requiere_revision = True

        motivo_revision = "Low confidence"

    # Caso 3: Predicción aceptada
    else:

        clase_final = clase_predicha

        requiere_revision = False

        motivo_revision = "Not referred"

    return {

        "predicted_class": clase_predicha,

        "final_class": clase_final,

        "confidence": confianza,

        "confidence_threshold": UMBRAL_CONFIANZA,

        "review_required": requiere_revision,

        "review_reason": motivo_revision,

        "probabilities": {

            clase: float(probabilidad)

            for clase, probabilidad in zip(
                NOMBRES,
                probabilidades
            )
        },

        "clinical_validation": False
    }

# 5. PREDICCIÓN COMPLETA DEL ECG

def predecir_ecg(
    ruta_csv,
    sampling_frequency_hz=FS
):

    # Cargar el modelo
    modelo = cargar_modelo()

    # Preprocesar el ECG original
    ecg_procesado = preprocesar_ecg(
        ruta_csv,
        sampling_frequency_hz
    )

    # Añadir dimensión de batch
    ecg_entrada = np.expand_dims(
        ecg_procesado,
        axis=0
    )

    # Realizar inferencia
    probabilidades = modelo(
        ecg_entrada,
        training=False
    ).numpy()[0]

    # Verificar dimensiones
    if probabilidades.shape != (N_CLASSES,):

        raise RuntimeError(
            "Invalid prediction shape."
        )

    # Verificar probabilidades
    if not np.isfinite(probabilidades).all():

        raise RuntimeError(
            "Invalid prediction probabilities."
        )

    if not np.isclose(
        probabilidades.sum(),
        1.0,
        atol=1e-5
    ):

        raise RuntimeError(
            "Invalid softmax probabilities."
        )

    # Aplicar mecanismo de revisión
    resultado = aplicar_umbral(probabilidades)

    return resultado

# 6. PRUEBA INDEPENDIENTE DEL MODELO

if __name__ == "__main__":

    ruta_ejemplo = (
        BASE_DIR
        / "examples"
        / "MUSE_20180114_120418_09000.csv"
    )

    modelo = cargar_modelo()

    print("=" * 60)
    print("ECG-RHYTHM AI - MODEL INFORMATION")
    print("=" * 60)

    print("Model:", MODEL_PATH.name)
    print("Architecture:", CONFIG["architecture"])
    print("Parameters:", modelo.count_params())
    print("Input shape:", modelo.input_shape)
    print("Output shape:", modelo.output_shape)
    print("Classes:", NOMBRES)
    print("Confidence threshold:", UMBRAL_CONFIANZA)

    print("\nModel loaded successfully")
    print("Model integrity verified")

    # Realizar predicción
    resultado = predecir_ecg(ruta_ejemplo)

    print("\n" + "=" * 60)
    print("ECG-RHYTHM AI - INFERENCE TEST")
    print("=" * 60)

    print("File:", ruta_ejemplo.name)

    print(
        json.dumps(
            resultado,
            indent=4
        )
    )

    # Comparar con el resultado obtenido en Colab
    assert resultado["predicted_class"] == "AFIB"

    assert resultado["final_class"] == "AFIB"

    assert resultado["review_required"] is False

    assert np.isclose(
        resultado["confidence"],
        0.95646896,
        atol=1e-3,
        rtol=0
    )

    print("\nInference completed successfully")
    print("Colab reference test passed")