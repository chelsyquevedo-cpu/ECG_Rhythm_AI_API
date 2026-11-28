# ECG-Rhythm AI

## Deep Learning-Based Multiclass Cardiac Rhythm Classification from 12-Lead ECG Signals

Academic Research Project

Yachay Tech University  
Biomedical Engineering  
Artificial Intelligence — IIS 2026

---

## 1. Project Overview

ECG-Rhythm AI is an academic research prototype designed
to classify cardiac rhythms from 12-lead electrocardiogram
signals using a deep learning CNN-LSTM architecture.

The system integrates signal preprocessing, artificial
intelligence, a REST API, user authentication, persistent
ECG history, and an interactive web dashboard.

The application is intended for research and educational
demonstrations and has not been clinically validated.

## 2. Objectives

- Develop a multiclass ECG classification model.
- Improve the classification strategy by reorganizing
  eight output categories into six categories.
- Implement a confidence-based review mechanism.
- Integrate the trained model into a REST API.
- Develop an interactive interface for ECG analysis.
- Store and retrieve previous analyses using SQLite.
- Evaluate software functionality through automated tests.

## 3. Dataset

The model was developed using the Chapman-Shaoxing
ECG dataset.

| Parameter | Value |
|---|---:|
| Total ECG records | 10,646 |
| Training records | 7,452 |
| Validation records | 1,597 |
| Test records | 1,597 |
| Sampling frequency | 500 Hz |
| Signal duration | 10 seconds |
| Number of leads | 12 |
| Samples per lead | 5,000 |

## 4. Classification Categories

| Label | Description |
|---|---|
| SB | Sinus Bradycardia |
| SR | Sinus Rhythm |
| AFIB | Atrial Fibrillation |
| ST | Sinus Tachycardia |
| SVT | Supraventricular Tachycardia |
| CARDIOLOGY_REVIEW | Experimental grouped review category |

The CARDIOLOGY_REVIEW category combines rhythm
categories that were more difficult to classify
individually in the previous model.

## 5. Signal Preprocessing

The preprocessing pipeline includes:

1. ECG format and dimensions validation.
2. Reflective padding.
3. Butterworth bandpass filtering (0.5–40 Hz).
4. Notch filtering (50 Hz).
5. Removal of padding.
6. Z-score normalization per ECG lead.
7. Conversion to float32.
8. Model input reshaping.

Model input shape:

(1, 5000, 12)

## 6. Deep Learning Architecture

The classification model uses a CNN-LSTM architecture.

Main components:

- Four Conv1D blocks.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Dropout.
- LSTM layer.
- Fully connected layer.
- Softmax output layer.

| Parameter | Value |
|---|---|
| Architecture | CNN-LSTM |
| Total parameters | 223,270 |
| Output categories | 6 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 16 |
| Maximum training epochs | 60 |
| Best checkpoint | Epoch 35 |

## 7. Model Results

### Classification Performance

| Metric | Result |
|---|---:|
| Test accuracy | 91.55% |
| Macro F1-score | 87.19% |
| Weighted F1-score | 91.18% |
| Macro precision | 87.64% |
| Macro sensitivity | 87.16% |
| Macro specificity | 98.31% |

### Confidence-Based Review

A confidence threshold of 0.85 was selected using
the validation dataset.

A recording is routed to CARDIOLOGY_REVIEW when:

- The predicted category is CARDIOLOGY_REVIEW.
- The maximum softmax score is below 0.85.

| Metric | Result |
|---|---:|
| Review recall before threshold | 52.00% |
| Review recall after threshold | 74.00% |
| Accepted accuracy | 96.01% |
| Coverage | 83.16% |
| Additional REVIEW records recovered | 33 |

Accepted accuracy refers only to predictions that
were not routed to review.

Softmax scores are not calibrated clinical probabilities.

## 8. Technologies Used

| Technology | Version / Description |
|---|---|
| Python | 3.13.5 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| NumPy | 2.4.6 |
| SciPy | 1.16.3 |
| Pandas | 3.1.1 |
| FastAPI | 0.165.0 |
| Uvicorn | 0.54.0 |
| Pytest | 9.2.0 |
| SQLite | Python standard library |
| HTML | Frontend structure |
| CSS | Interface design |
| JavaScript | Frontend functionality |
| Google Colab | Model development |
| Visual Studio Code | Application development |

## 9. System Architecture

The system is organized into four main components:

Web Dashboard
       |
       v
FastAPI REST Backend
       |
       +----------------------+
       |                      |
       v                      v
CNN-LSTM Model          SQLite Database
       |
       v
ECG Classification

## 10. Project Structure

```text
ECG_Rhythm_AI_API/
|
|-- app/
|   |-- __init__.py
|   |-- main.py
|   |-- preprocessing.py
|   |-- inference.py
|   |-- database.py
|   |-- auth.py
|   |-- workspace.py
|   |-- index.html
|
|-- models/
|   |-- modelo_final_6clases.keras
|   |-- model_config.json
|   |-- final_results.json
|
|-- examples/
|   |-- MUSE_20180114_120418_09000.csv
|
|-- tests/
|   |-- test_api.py
|   |-- test_workspace.py
|
|-- data/
|   |-- ecg_rhythm.db
|
|-- requirements.txt
|-- requirements-lock.txt
|-- README.md
|-- .gitignore
```

The local database is generated automatically.

The trained model and example ECG must be provided
separately if they are excluded from the repository.

## 11. REST API Endpoints

### General and Model Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Project information |
| GET | /health | Server status |
| GET | /model/info | Model information |
| GET | /model/metrics | Scientific results |
| POST | /predict | ECG classification |
| GET | /docs | API documentation |

### Authentication Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /workspace/auth/register | User registration |
| POST | /workspace/auth/login | User login |
| POST | /workspace/auth/logout | User logout |
| GET | /workspace/auth/me | Current user |

### Workspace Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /workspace/predict | Analyze and store ECG |
| GET | /workspace/history | Retrieve user history |
| GET | /workspace/history/{id} | Retrieve analysis |
| GET | /workspace/history/{id}/ecg | Retrieve ECG |
| DELETE | /workspace/history | Clear user history |

### Web Application

| Method | Endpoint | Description |
|---|---|---|
| GET | /demo | Interactive dashboard |
| GET | /demo/performance | Model performance |

## 12. Application Features

- User registration and authentication.
- Anonymous case identification.
- CSV ECG file upload.
- Visualization of individual ECG leads.
- Live CNN-LSTM inference.
- Classification probabilities.
- Confidence-based review decisions.
- Model performance visualization.
- Persistent analysis history.
- Retrieval of previous ECG recordings.
- User account isolation.
- API documentation access.

## 13. Installation

Python 3.13 is required for the tested environment.

Create a virtual environment using a short path
to avoid Windows path-length limitations.

Windows PowerShell:

```powershell
py -3.13 -m venv "$env:USERPROFILE\venvs\ecg"

& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe" -m pip install -r requirements-lock.txt
```

Place the trained Keras model, model configuration,
and final results inside the models directory.

Place the reference ECG file inside the examples
directory to reproduce the automated tests.

## 14. Running the Application

Execute the following command from the project root:

```powershell
& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Web application:

http://127.0.0.1:8000/demo

Interactive API documentation:

http://127.0.0.1:8000/docs

## 15. Software Testing

Run the complete automated test suite:

```powershell
& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe" -m pytest tests -v
```

### Test Results

| Test group | Result |
|---|---|
| Manual REST API tests | 5/5 passed |
| Functional application checks | 9/9 passed |
| Original automated tests | 14/14 passed |
| Additional workspace tests | 7/7 passed |
| Total automated tests | 21/21 passed |

Final automated test execution:

```text
21 passed, 1 warning in 40.69s
```

The warning is related to the HTTP client dependency
and did not cause any test failures.

Software testing does not constitute clinical validation.

## 16. Data Privacy and Security

The application uses anonymous case codes for
research demonstrations.

User passwords are stored using salted PBKDF2 hashing.

The SQLite database and ECG recordings are excluded
from the public repository.

This prototype is intended for local demonstrations.
The database is not encrypted, and the system is not
intended to store identifiable patient information.

## 17. Limitations

- No external clinical validation.
- No prospective evaluation with new patients.
- Limited performance for the grouped REVIEW category.
- Some REVIEW records remain non-referred.
- Softmax scores are not clinically calibrated.
- The model requires 10-second, 12-lead digital ECGs.
- Photographs of printed ECGs are not supported.
- The current application is intended for local use.

## 18. Future Work

- ECG image digitization.
- External clinical validation.
- Usability evaluation with additional users.
- Improved classification of minority rhythm categories.
- Integration with medical ECG acquisition systems.
- Investigation of PPG-based rhythm monitoring.
- Mobile application development.
- Secure cloud deployment.

## 19. Use of Artificial Intelligence in Development

ChatGPT was used as a development assistance tool
for code generation, debugging, interface design,
technical documentation, and software testing.

The cardiac rhythm classification model is a dedicated
CNN-LSTM trained using ECG signals.

The application does not depend on a generative
AI API to perform ECG classification.

## 20. Disclaimer

ECG-Rhythm AI is an academic research prototype.

It is not a certified medical device and must not be
used for autonomous clinical diagnosis or treatment
decisions.

Results require professional interpretation.

---

ECG-Rhythm AI  
Yachay Tech University — 2026