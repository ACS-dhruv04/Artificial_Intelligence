import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'cardio_secret_key_2024')

    # ── MySQL ──────────────────────────────────────────────────
    MYSQL_HOST     = os.environ.get('MYSQL_HOST',     'localhost')
    MYSQL_PORT     = int(os.environ.get('MYSQL_PORT', 3307))
    MYSQL_USER     = os.environ.get('MYSQL_USER',     'root')
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', 'Dhruv@1304')   # ← change this
    MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE', 'cardio_db')
