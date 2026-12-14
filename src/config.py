"""Настройки проекта: пути и подключение к БД (берутся из .env или переменных окружения)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
SQL_DIR = ROOT_DIR / "sql"
MODELS_DIR = ROOT_DIR / "models"

DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "credit_scoring")
DB_USER = os.getenv("POSTGRES_USER", "scoring")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "scoring")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

DB_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Защищенные признаки: в модель не идут, хранятся отдельно для аудита fairness
PROTECTED = ["code_gender", "name_family_status"]
