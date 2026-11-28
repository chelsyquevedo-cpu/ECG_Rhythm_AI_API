# ECG-Rhythm AI
# preprocessing.py
# Preprocesamiento de señales ECG

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.signal import sosfiltfilt

# 1. CARGAR CONFIGURACIÓN DEL MODELO

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = BASE_DIR / "models" / "model_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as archivo:
    CONFIG = json.load(archivo)


# Parámetros de entrada
FS = CONFIG["input"]["sampling_frequency_hz"]

N_SAMPLES = CONFIG["input"]["shape"][1]

N_LEADS = CONFIG["input"]["number_of_leads"]

NOMBRES_LEADS = CONFIG["input"]["lead_names"]


# Parámetros de preprocesamiento
PREPROCESSING = CONFIG["preprocessing"]

PAD_MARGIN = PREPROCESSING["padding_samples_each_side"]

SOS_BANDPASS = np.asarray(
    PREPROCESSING["bandpass"]["sos_coefficients"],
    dtype=np.float64
)

SOS_NOTCH = np.asarray(
    PREPROCESSING["notch"]["sos_coefficients"],
    dtype=np.float64
)


# 2. CARGAR Y VALIDAR ARCHIVO ECG

def cargar_ecg(ruta_csv):

    datos = pd.read_csv(ruta_csv)

    # Verificar las derivaciones
    faltantes = [
        lead for lead in NOMBRES_LEADS
        if lead not in datos.columns
    ]

    if faltantes:
        raise ValueError(
            f"Missing ECG leads: {faltantes}"
        )

    # Verificar cantidad de columnas
    if len(datos.columns) != N_LEADS:
        raise ValueError(
            f"Expected {N_LEADS} ECG leads."
        )

    # Mantener el orden utilizado en el entrenamiento
    datos = datos[NOMBRES_LEADS]

    # Convertir a matriz numérica
    senal = datos.to_numpy(dtype=np.float32)

    # Verificar dimensiones
    if senal.shape != (N_SAMPLES, N_LEADS):
        raise ValueError(
            f"Invalid ECG shape: {senal.shape}. "
            f"Expected: {(N_SAMPLES, N_LEADS)}"
        )

    # Verificar valores inválidos
    if not np.isfinite(senal).all():
        raise ValueError(
            "ECG contains NaN or infinite values."
        )

    return senal


# 3. FILTRADO DE LA SEÑAL

def filtrar_senal(senal):

    n = senal.shape[0]

    # Padding reflectante
    senal_extendida = np.pad(
        senal,
        ((PAD_MARGIN, PAD_MARGIN), (0, 0)),
        mode="reflect"
    )

    # Filtro Butterworth
    senal_filtrada = sosfiltfilt(
        SOS_BANDPASS,
        senal_extendida,
        axis=0
    )

    # Filtro Notch
    senal_filtrada = sosfiltfilt(
        SOS_NOTCH,
        senal_filtrada,
        axis=0
    )

    # Eliminar padding
    senal_filtrada = senal_filtrada[
        PAD_MARGIN:PAD_MARGIN + n,
        :
    ]

    return senal_filtrada

# 4. NORMALIZACIÓN Z-SCORE

def normalizar_senal(senal):

    media = np.mean(
        senal,
        axis=0,
        keepdims=True
    )

    desviacion = np.std(
        senal,
        axis=0,
        keepdims=True
    )

    # Evitar divisiones por cero
    desviacion = np.where(
        desviacion == 0,
        1.0,
        desviacion
    )

    senal_normalizada = (
        senal - media
    ) / desviacion

    return senal_normalizada

# 5. PIPELINE COMPLETO DE PREPROCESAMIENTO

def preprocesar_ecg(ruta_csv, sampling_frequency_hz=FS):

    # Verificar frecuencia declarada
    if sampling_frequency_hz != FS:
        raise ValueError(
            f"Expected sampling frequency: {FS} Hz."
        )

    # Cargar señal original
    senal = cargar_ecg(ruta_csv)

    # Aplicar filtros
    senal = filtrar_senal(senal)

    # Normalizar
    senal = normalizar_senal(senal)

    # Convertir al formato del modelo
    senal = senal.astype(np.float32)

    # Verificar resultado final
    if not np.isfinite(senal).all():
        raise ValueError(
            "Invalid values after preprocessing."
        )

    return senal


# 6. PRUEBA INDEPENDIENTE

if __name__ == "__main__":

    ruta_ejemplo = (
        BASE_DIR
        / "examples"
        / "MUSE_20180114_120418_09000.csv"
    )

    ecg = preprocesar_ecg(ruta_ejemplo)

    print("=" * 60)
    print("ECG-RHYTHM AI - PREPROCESSING TEST")
    print("=" * 60)

    print("File:", ruta_ejemplo.name)
    print("Sampling frequency:", FS, "Hz")
    print("ECG shape:", ecg.shape)
    print("Data type:", ecg.dtype)

    print("\nMean per lead:")
    print(np.round(ecg.mean(axis=0), 5))

    print("\nStandard deviation per lead:")
    print(np.round(ecg.std(axis=0), 5))

    print("\nPreprocessing completed successfully")