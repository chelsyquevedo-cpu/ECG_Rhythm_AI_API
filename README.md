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
|-- training/
|   |-- FINAL_PROYECT_QUEVEDO_.ipynb
|
|-- data/                      (created automatically)
|   |-- ecg_rhythm.db
|
|-- requirements.txt
|-- requirements-lock.txt
|-- .python-version
|-- README.md
|-- .gitignore
```

The repository already includes everything needed to
run the application: the trained model, its
configuration, the evaluation results and the example
ECG. Nothing has to be downloaded or copied manually.

The `data/` folder and the SQLite database are created
automatically the first time the application runs.

The training notebook (`training/`) was executed on
Google Colab with a GPU, and all its outputs are saved.
It does **not** need to be executed to use or test the
application.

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

> **⚠️ Python 3.13 is required — exactly version 3.13.**
>
> Python 3.14 or newer will **not** work: TensorFlow 2.21
> is not available for it and the installation fails with
> `No matching distribution found for tensorflow==2.21.0`.
>
> The project was developed and tested with
> **Python 3.13.5** on Windows. Any 3.13.x release works.
> Download it from https://www.python.org/downloads/
> (look for a 3.13.x release). Python 3.14 and 3.13 can
> be installed side by side.

### Step 1 — Get the project

```bash
git clone https://github.com/chelsyquevedo-cpu/ECG_Rhythm_AI_API.git
cd ECG_Rhythm_AI_API
```

Alternatively, use **Code → Download ZIP** on GitHub,
extract it and open a terminal inside the extracted folder.

All the following commands must be executed from the
project root folder (the folder that contains `app/`).

### Step 2 — Create the environment and install dependencies

`requirements-lock.txt` contains the exact versions of
every package used in the tested environment. Use it to
obtain identical results.

**Windows (PowerShell)**

The virtual environment is created in a short path to
avoid Windows path-length limitations.

```powershell
py -3.13 -m venv "$env:USERPROFILE\venvs\ecg"

& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe" -m pip install -r requirements-lock.txt
```

**macOS / Linux (Terminal)**

```bash
python3.13 -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements-lock.txt
```

To confirm the correct version was used:

```bash
python --version      # must print Python 3.13.x
```

## 14. Running the Application

**Windows (PowerShell)**

```powershell
& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux** (with the environment activated)

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

When the terminal shows `API ready` and
`Uvicorn running on http://127.0.0.1:8000`, open:

- Web application: http://127.0.0.1:8000/demo
- Interactive API documentation: http://127.0.0.1:8000/docs

Stop the server with `Ctrl + C`.

> TensorFlow prints informational messages at start-up,
> such as `Could not find cuda drivers on your machine,
> GPU will not be used` or messages about CPU
> instructions. **These are normal and are not errors.**
> The model runs on the CPU; no GPU is needed.

### First use of the web application

The dashboard opens with a sign-in window. Accounts are
stored only in the local database, so on a new computer
an account must be created first:

1. Click **Create account**.
2. Enter a username (3–32 lowercase letters, numbers or
   underscores), a display alias and a password of at
   least 8 characters.
3. Select the example file
   `examples/MUSE_20180114_120418_09000.csv`.
4. Keep the sampling frequency at **500 Hz** and click
   **Run ECG analysis**.

Optionally, a demo account (`usuario_prueba`) can be
created from the terminal. The password is typed locally
and is never stored in the repository:

```bash
python -m app.database --demo
```

(On Windows, replace `python` with
`& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe"`.)

## 15. Software Testing

Run the complete automated test suite:

**Windows (PowerShell)**

```powershell
& "$env:USERPROFILE\venvs\ecg\Scripts\python.exe" -m pytest tests -v
```

**macOS / Linux**

```bash
python -m pytest tests -v
```

The tests use a temporary database and do not modify
the application data.

### Expected Results

These results should be obtained on any computer that
follows the steps above.

**Automated tests**

```text
21 passed, 1 warning
```

**Prediction for the example ECG**
(`examples/MUSE_20180114_120418_09000.csv`, reference
rhythm: AFIB), obtained in the web application or with:

```bash
python -m app.inference
```

| Field | Expected value |
|---|---|
| Predicted class | AFIB |
| Final class | AFIB |
| Confidence | 95.65% (0.9565) |
| CARDIOLOGY_REVIEW probability | 4.31% |
| Review required | No (Not referred) |

The script ends with `Colab reference test passed`.
Differences below 0.001 in the confidence are expected
between computers (CPU vs. GPU floating-point
arithmetic) and do not change the result.

The model file is verified with a SHA-256 checksum
when the application starts, so every computer uses
exactly the same trained model.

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