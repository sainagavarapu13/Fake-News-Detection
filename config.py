import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.getenv("FLASK_SECRET_KEY") or os.urandom(32)
MONGODB_URI = os.getenv("MONGODB_URI", "")

APP_NAME = "FactCheck AI - AI-Powered Fake News Detection System"

MAX_INPUT_LENGTH = 20000
MIN_INPUT_LENGTH = 50
MIN_ARTICLE_WORDS = 50
