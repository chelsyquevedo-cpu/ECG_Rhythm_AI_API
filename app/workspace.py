"""Rutas autenticadas del dashboard; conserva los endpoints originales de la API."""
import json
import re
import secrets
import time
from datetime import datetime, timezone
from io import BytesIO, StringIO

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from app import database as db
from app.auth import current_user, check_origin
from app.preprocessing import FS, N_SAMPLES, N_LEADS, NOMBRES_LEADS, cargar_ecg
from app.inference import predecir_ecg

router = APIRouter(prefix='/workspace', tags=['Dashboard'])
MAX_FILE_SIZE = 5 * 1024 * 1024


def public_record(row):
    result = json.loads(row['result_json'])
    return {'id': row['id'], 'case_code': row['case_code'],
            'created_at': datetime.fromtimestamp(row['created_at'], timezone.utc).isoformat(),
            'result': result}


@router.post('/predict', dependencies=[Depends(check_origin)])
def predict_and_save(file: UploadFile = File(...), sampling_frequency_hz: int = Form(...),
                     case_code: str = Form(''), user=Depends(current_user)):
    code = case_code.strip() or 'DEMO-' + secrets.token_hex(4).upper()
    try:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,24}', code):
            raise HTTPException(422, 'Case code: use only letters, numbers, hyphens or underscores (1-24).')
        if not (file.filename or '').lower().endswith('.csv'):
            raise HTTPException(400, 'Only CSV files are supported.')
        if sampling_frequency_hz != FS:
            raise HTTPException(422, f'Expected sampling frequency: {FS} Hz.')
        raw = file.file.read(MAX_FILE_SIZE + 1)
        if len(raw) > MAX_FILE_SIZE:
            raise HTTPException(413, 'File exceeds the 5 MiB limit.')
        if not raw:
            raise HTTPException(400, 'The uploaded file is empty.')
        # Guardar solo las columnas numericas validadas, sin nombre original ni metadatos.
        try:
            signal = cargar_ecg(BytesIO(raw))
            result = predecir_ecg(BytesIO(raw), sampling_frequency_hz)
        except ValueError:
            raise HTTPException(422, f'Invalid ECG data. Expected {N_SAMPLES} samples and {N_LEADS} leads.') from None
        clean = StringIO()
        np.savetxt(clean, signal, fmt='%.9g', delimiter=',', header=','.join(NOMBRES_LEADS), comments='')
        output = {'status': 'success', 'sampling_frequency_hz': sampling_frequency_hz,
                  'signal_duration_seconds': N_SAMPLES / FS, 'number_of_leads': N_LEADS, **result,
                  'clinical_validation': False,
                  'disclaimer': 'Academic research prototype. Not clinically validated. Not intended for autonomous diagnosis.'}
        now = int(time.time())
        with db.connect() as con:
            cur = con.execute('INSERT INTO analyses(user_id,case_code,created_at,result_json,raw_csv) VALUES(?,?,?,?,?)',
                              (user['id'], code, now, json.dumps(output, allow_nan=False), clean.getvalue().encode('utf-8')))
            analysis_id = cur.lastrowid
        return {**output, 'analysis_id': analysis_id, 'case_code': code,
                'created_at': datetime.fromtimestamp(now, timezone.utc).isoformat()}
    finally:
        file.file.close()


@router.get('/history')
def history(user=Depends(current_user)):
    with db.connect() as con:
        rows = con.execute('SELECT id,case_code,created_at,result_json FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 100',
                           (user['id'],)).fetchall()
    return {'analyses': [public_record(row) for row in rows]}


@router.get('/history/{analysis_id}')
def history_detail(analysis_id: int, user=Depends(current_user)):
    with db.connect() as con:
        row = con.execute('SELECT id,case_code,created_at,result_json FROM analyses WHERE id=? AND user_id=?',
                          (analysis_id, user['id'])).fetchone()
    if not row:
        raise HTTPException(404, 'Analysis not found.')
    return public_record(row)


@router.get('/history/{analysis_id}/ecg')
def history_ecg(analysis_id: int, user=Depends(current_user)):
    with db.connect() as con:
        row = con.execute('SELECT raw_csv FROM analyses WHERE id=? AND user_id=?', (analysis_id, user['id'])).fetchone()
    if not row:
        raise HTTPException(404, 'Analysis not found.')
    return Response(content=row['raw_csv'], media_type='text/csv', headers={'Cache-Control': 'no-store'})


@router.delete('/history', dependencies=[Depends(check_origin)])
def clear_history(user=Depends(current_user)):
    with db.connect() as con:
        count = con.execute('DELETE FROM analyses WHERE user_id=?', (user['id'],)).rowcount
    return {'deleted': count}
