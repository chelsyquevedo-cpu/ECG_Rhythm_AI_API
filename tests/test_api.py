# Pruebas automatizadas de la API REST

from pathlib import Path

import numpy as np
import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.inference import aplicar_umbral

# 1. CONFIGURACIÓN

BASE_DIR = Path(__file__).resolve().parent.parent

ECG_PATH = (
    BASE_DIR
    / "examples"
    / "MUSE_20180114_120418_09000.csv"
)


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client

# TEST 01 - ENDPOINT PRINCIPAL

def test_inicio(client):

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "ECG-Rhythm AI"
    assert data["status"] == "online"
    assert data["architecture"] == "CNN-LSTM"
    assert data["clinical_validation"] is False

# TEST 02 - ESTADO DEL SERVIDOR

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True

# TEST 03 - INFORMACIÓN DEL MODELO

def test_model_info(client):

    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["architecture"] == "CNN-LSTM"
    assert data["parameters"] == 223270
    assert data["input_shape"] == [5000, 12]
    assert data["sampling_frequency_hz"] == 500
    assert data["signal_duration_seconds"] == 10
    assert data["number_of_leads"] == 12
    assert data["number_of_classes"] == 6
    assert data["confidence_threshold"] == 0.85

    assert data["classes"] == [
        "SB",
        "SR",
        "AFIB",
        "ST",
        "SVT",
        "CARDIOLOGY_REVIEW"
    ]

# TEST 04 - MÉTRICAS DEL MODELO

def test_model_metrics(client):

    response = client.get("/model/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["dataset"]["total_records"] == 10646
    assert data["dataset"]["training_records"] == 7452
    assert data["dataset"]["validation_records"] == 1597
    assert data["dataset"]["test_records"] == 1597
    assert data["training"]["best_epoch"] == 35

    assert data["confidence_gate"]["threshold"] == 0.85

    assert data["confidence_gate"]["review_recall_gate"] == (
        pytest.approx(0.74)
    )

    assert data["threshold_configuration"]["selected_on"] == (
        "validation"
    )

# TEST 05 - PREDICCIÓN CON ECG REAL

def test_predict_real_ecg(client):

    assert ECG_PATH.is_file()

    with open(ECG_PATH, "rb") as archivo:

        response = client.post(
            "/predict",
            files={
                "file": (
                    ECG_PATH.name,
                    archivo,
                    "text/csv"
                )
            },
            data={
                "sampling_frequency_hz": 500
            }
        )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["predicted_class"] == "AFIB"
    assert data["final_class"] == "AFIB"

    assert data["confidence"] == pytest.approx(
        0.95646896,
        abs=1e-3
    )

    assert data["confidence_threshold"] == 0.85
    assert data["review_required"] is False
    assert data["clinical_validation"] is False
    assert len(data["probabilities"]) == 6

    assert all(
        0 <= valor <= 1
        for valor in data["probabilities"].values()
    )

    assert sum(
        data["probabilities"].values()
    ) == pytest.approx(1.0, abs=1e-5)

# TEST 06 - FRECUENCIA INCORRECTA

def test_invalid_sampling_frequency(client):

    with open(ECG_PATH, "rb") as archivo:

        response = client.post(
            "/predict",
            files={
                "file": (
                    ECG_PATH.name,
                    archivo,
                    "text/csv"
                )
            },
            data={
                "sampling_frequency_hz": 250
            }
        )

    assert response.status_code == 422

    assert response.json()["detail"] == (
        "Expected sampling frequency: 500 Hz."
    )

# TEST 07 - EXTENSIÓN INCORRECTA

def test_invalid_file_extension(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid.txt",
                b"Invalid ECG file",
                "text/plain"
            )
        },
        data={
            "sampling_frequency_hz": 500
        }
    )

    assert response.status_code == 400

# TEST 08 - ARCHIVO VACÍO

def test_empty_file(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "empty.csv",
                b"",
                "text/csv"
            )
        },
        data={
            "sampling_frequency_hz": 500
        }
    )

    assert response.status_code == 400

# TEST 09 - DIMENSIONES INCORRECTAS

def test_invalid_ecg_shape(client):

    contenido = b"I,II\n1,2\n3,4"

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid_ecg.csv",
                contenido,
                "text/csv"
            )
        },
        data={
            "sampling_frequency_hz": 500
        }
    )

    assert response.status_code == 422

# TEST 10 - CAMPO OBLIGATORIO AUSENTE

def test_missing_sampling_frequency(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "ecg.csv",
                b"I,II\n1,2",
                "text/csv"
            )
        }
    )

    assert response.status_code == 422

# TEST 11 - PREDICCIÓN DE ALTA CONFIANZA

def test_high_confidence():

    probabilidades = np.array([
        0.90,
        0.02,
        0.02,
        0.02,
        0.02,
        0.02
    ])

    resultado = aplicar_umbral(probabilidades)

    assert resultado["predicted_class"] == "SB"
    assert resultado["final_class"] == "SB"
    assert resultado["review_required"] is False


# TEST 12 - PREDICCIÓN DE BAJA CONFIANZA

def test_low_confidence():

    probabilidades = np.array([
        0.70,
        0.06,
        0.06,
        0.06,
        0.06,
        0.06
    ])

    resultado = aplicar_umbral(probabilidades)

    assert resultado["predicted_class"] == "SB"
    assert resultado["final_class"] == "CARDIOLOGY_REVIEW"
    assert resultado["review_required"] is True
    assert resultado["review_reason"] == "Low confidence"


# TEST 13 - PREDICCIÓN DIRECTA DE REVIEW

def test_direct_review():

    probabilidades = np.array([
        0.02,
        0.02,
        0.02,
        0.02,
        0.02,
        0.90
    ])

    resultado = aplicar_umbral(probabilidades)

    assert resultado["predicted_class"] == "CARDIOLOGY_REVIEW"
    assert resultado["final_class"] == "CARDIOLOGY_REVIEW"
    assert resultado["review_required"] is True

    assert resultado["review_reason"] == (
        "Model predicted REVIEW"
    )



# TEST 14 - VALOR EXACTO DEL UMBRAL

def test_exact_threshold():

    probabilidades = np.array([
        0.85,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03
    ])

    resultado = aplicar_umbral(probabilidades)

    assert resultado["confidence"] == pytest.approx(0.85)
    assert resultado["final_class"] == "SB"
    assert resultado["review_required"] is False