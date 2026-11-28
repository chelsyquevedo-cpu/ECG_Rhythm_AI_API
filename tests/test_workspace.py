"""Pruebas de registro, autenticacion y persistencia en una BD temporal."""
from pathlib import Path
import sqlite3
import pytest
from fastapi.testclient import TestClient
from app.main import app

EXAMPLE = Path(__file__).resolve().parent.parent / 'examples' / 'MUSE_20180114_120418_09000.csv'
PASSWORD = 'LocalDemoTest2026!'


@pytest.fixture
def client(tmp_path, monkeypatch):
    db = tmp_path / 'test_ecg.db'
    monkeypatch.setenv('ECG_DB_PATH', str(db))
    with TestClient(app) as c:
        yield c, db


def register(c, username='usuario_prueba'):
    return c.post('/workspace/auth/register', json={'username': username, 'alias': 'Usuario Prueba', 'password': PASSWORD})


def login(c, username='usuario_prueba', password=PASSWORD):
    return c.post('/workspace/auth/login', json={'username': username, 'password': password})


def upload(c, code='DEMO-001', fs=500):
    with EXAMPLE.open('rb') as f:
        return c.post('/workspace/predict', files={'file': (EXAMPLE.name, f, 'text/csv')},
                      data={'case_code': code, 'sampling_frequency_hz': fs})


def test_workspace_requires_login(client):
    c, _ = client
    assert c.get('/workspace/auth/me').status_code == 401
    assert c.get('/workspace/history').status_code == 401
    assert c.get('/workspace/history/1/ecg').status_code == 401
    assert c.post('/workspace/predict', files={'file': ('x.csv', b'I,II\n1,2', 'text/csv')}, data={'sampling_frequency_hz': 500}).status_code == 401


def test_workspace_registration_and_hash(client):
    c, db = client
    response = register(c)
    assert response.status_code == 201
    assert response.json()['user']['username'] == 'usuario_prueba'
    assert 'httponly' in response.headers['set-cookie'].lower()
    assert c.get('/workspace/auth/me').json()['user']['alias'] == 'Usuario Prueba'
    with sqlite3.connect(db) as con:
        salt, digest = con.execute('SELECT salt,password_hash FROM users').fetchone()
    assert len(salt) == 32 and len(digest) == 64 and digest != PASSWORD
    assert register(c).status_code == 409


def test_workspace_login_logout(client):
    c, _ = client
    assert register(c).status_code == 201
    assert c.post('/workspace/auth/logout').status_code == 200
    assert c.get('/workspace/auth/me').status_code == 401
    assert login(c, password='IncorrectPassword').status_code == 401
    assert login(c).status_code == 200
    assert c.get('/workspace/auth/me').status_code == 200


def test_workspace_prediction_and_persistence(client):
    c, db = client
    assert register(c).status_code == 201
    response = upload(c)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['predicted_class'] == 'AFIB'
    assert data['confidence'] == pytest.approx(0.95646896, abs=1e-3)
    assert data['clinical_validation'] is False
    assert data['case_code'] == 'DEMO-001'
    analysis_id = data['analysis_id']
    assert c.post('/workspace/auth/logout').status_code == 200
    assert login(c).status_code == 200
    saved = c.get('/workspace/history').json()['analyses']
    assert len(saved) == 1 and saved[0]['id'] == analysis_id
    detail = c.get(f'/workspace/history/{analysis_id}').json()
    assert detail['result']['predicted_class'] == 'AFIB'
    raw = c.get(f'/workspace/history/{analysis_id}/ecg')
    assert raw.status_code == 200
    assert raw.text.splitlines()[0] == 'I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6'
    assert len(raw.text.splitlines()) == 5001
    with sqlite3.connect(db) as con:
        assert con.execute('SELECT COUNT(*) FROM analyses').fetchone()[0] == 1


def test_workspace_account_isolation(client):
    c, _ = client
    assert register(c, 'demo_a').status_code == 201
    r = upload(c)
    assert r.status_code == 200
    analysis_id = r.json()['analysis_id']
    assert c.post('/workspace/auth/logout').status_code == 200
    assert register(c, 'demo_b').status_code == 201
    assert c.get('/workspace/history').json()['analyses'] == []
    assert c.get(f'/workspace/history/{analysis_id}').status_code == 404
    assert c.get(f'/workspace/history/{analysis_id}/ecg').status_code == 404
    assert c.delete('/workspace/history').json()['deleted'] == 0
    assert c.post('/workspace/auth/logout').status_code == 200
    assert login(c, 'demo_a').status_code == 200
    assert len(c.get('/workspace/history').json()['analyses']) == 1
    assert c.delete('/workspace/history').json()['deleted'] == 1
    assert c.get('/workspace/history').json()['analyses'] == []


def test_workspace_rejects_invalid_input(client):
    c, _ = client
    assert register(c).status_code == 201
    assert upload(c, fs=250).status_code == 422
    assert c.post('/workspace/predict', files={'file': ('invalid.csv', b'I,II\n1,2', 'text/csv')}, data={'sampling_frequency_hz': 500}).status_code == 422
    assert c.get('/workspace/history').json()['analyses'] == []
    assert c.delete('/workspace/history', headers={'Origin': 'http://untrusted.example'}).status_code == 403


def test_workspace_demo_page(client):
    c, _ = client
    r = c.get('/demo')
    assert r.status_code == 200
    assert 'authDialog' in r.text and '/workspace/predict' in r.text
