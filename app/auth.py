"""Autenticacion del dashboard local. No preparada para despliegue publico."""
import sqlite3
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from app import database as db

COOKIE = 'ecg_session'
router = APIRouter(prefix='/workspace/auth', tags=['Dashboard authentication'])


class Login(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=128)


class Register(Login):
    alias: str = Field(min_length=1, max_length=40)


def check_origin(request: Request):
    # Evitar solicitudes de escritura originadas en otras paginas.
    origin = request.headers.get('origin')
    if origin and origin != f'{request.url.scheme}://{request.url.netloc}':
        raise HTTPException(403, 'Cross-origin request rejected.')


def current_user(request: Request, response: Response):
    response.headers['Cache-Control'] = 'no-store'
    user = db.session_user(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(401, 'Sign in required.')
    return user


def set_session(request, response, user):
    db.end_session(request.cookies.get(COOKIE))
    token = db.new_session(user['id'])
    response.set_cookie(COOKIE, token, httponly=True, samesite='strict',
                        secure=request.url.scheme == 'https', max_age=db.SESSION_SECONDS, path='/')
    response.headers['Cache-Control'] = 'no-store'
    return {'user': user}


@router.post('/register', status_code=201, dependencies=[Depends(check_origin)])
def register(data: Register, request: Request, response: Response):
    try:
        user = db.create_user(data.username, data.alias, data.password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except sqlite3.IntegrityError:
        raise HTTPException(409, 'Username already exists.') from None
    return set_session(request, response, user)


@router.post('/login', dependencies=[Depends(check_origin)])
def login(data: Login, request: Request, response: Response):
    user = db.authenticate(data.username, data.password)
    if not user:
        raise HTTPException(401, 'Invalid username or password.')
    return set_session(request, response, user)


@router.get('/me')
def me(user=Depends(current_user)):
    return {'user': user}


@router.post('/logout', dependencies=[Depends(check_origin)])
def logout(request: Request, response: Response):
    db.end_session(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path='/')
    response.headers['Cache-Control'] = 'no-store'
    return {'status': 'signed_out'}
