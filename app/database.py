"""SQLite local para cuentas y ECG de investigacion anonimizados."""
import argparse
import getpass
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SESSION_SECONDS = 8 * 60 * 60
DEMO_USERNAME = 'usuario_prueba'
DEMO_ALIAS = 'Usuario Prueba'


def db_path():
    return Path(os.environ.get('ECG_DB_PATH', str(BASE_DIR / 'data' / 'ecg_rhythm.db')))


@contextmanager
def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys = ON')
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db():
    with connect() as con:
        con.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            alias TEXT NOT NULL,
            salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            case_code TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            result_json TEXT NOT NULL,
            raw_csv BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS analyses_user ON analyses(user_id, id DESC);
        ''')


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), 600_000).hex()


def create_user(username, alias, password):
    username = username.strip().lower()
    alias = alias.strip()
    if not re.fullmatch(r'[a-z0-9_]{3,32}', username):
        raise ValueError('Username: 3-32 letters, numbers or underscores.')
    if not 1 <= len(alias) <= 40:
        raise ValueError('Use a display alias of 1-40 characters.')
    if not 8 <= len(password) <= 128:
        raise ValueError('Password must contain 8-128 characters.')
    salt = secrets.token_hex(16)
    digest = hash_password(password, salt)
    init_db()
    with connect() as con:
        cur = con.execute('INSERT INTO users(username,alias,salt,password_hash,created_at) VALUES(?,?,?,?,?)',
                          (username, alias, salt, digest, int(time.time())))
        return {'id': cur.lastrowid, 'username': username, 'alias': alias}


def authenticate(username, password):
    init_db()
    with connect() as con:
        row = con.execute('SELECT * FROM users WHERE username=?', (username.strip().lower(),)).fetchone()
    salt = row['salt'] if row else '00' * 16
    # Igual trabajo criptografico aun cuando la cuenta no existe.
    digest = hash_password(password, salt)
    if row is None or not hmac.compare_digest(digest, row['password_hash']):
        return None
    return {key: row[key] for key in ('id', 'username', 'alias')}


def token_hash(token):
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def new_session(user_id):
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with connect() as con:
        con.execute('DELETE FROM sessions WHERE expires_at <= ?', (now,))
        con.execute('INSERT INTO sessions VALUES(?,?,?)', (token_hash(token), user_id, now + SESSION_SECONDS))
    return token


def session_user(token):
    if not token or len(token) > 128:
        return None
    init_db()
    with connect() as con:
        row = con.execute('''SELECT u.id,u.username,u.alias FROM sessions s JOIN users u ON u.id=s.user_id
                             WHERE s.token_hash=? AND s.expires_at>?''',
                          (token_hash(token), int(time.time()))).fetchone()
    return dict(row) if row else None


def end_session(token):
    if token and len(token) <= 128:
        init_db()
        with connect() as con:
            con.execute('DELETE FROM sessions WHERE token_hash=?', (token_hash(token),))


def main():
    parser = argparse.ArgumentParser(description='Initialize the local ECG research database.')
    parser.add_argument('--demo', action='store_true', help='Create the demo account using a password entered locally.')
    args = parser.parse_args()
    init_db()
    print('SQLite database initialized:', db_path())
    if args.demo:
        with connect() as con:
            exists = con.execute('SELECT 1 FROM users WHERE username=?', (DEMO_USERNAME,)).fetchone()
        if exists:
            print('Demo account already exists. Password unchanged.')
            return
        password = getpass.getpass('Demo password (at least 8 characters): ')
        if password != getpass.getpass('Repeat demo password: '):
            raise SystemExit('Passwords do not match. No account created.')
        try:
            create_user(DEMO_USERNAME, DEMO_ALIAS, password)
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise SystemExit('Account not created: ' + str(exc))
        print('Demo account created:', DEMO_USERNAME)


if __name__ == '__main__':
    main()
