import os
from pathlib import Path

from dotenv import load_dotenv

# ---------- المسارات ----------
ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "kb"
MODELS_DIR = ROOT_DIR / "models"
BERT_MODEL_DIR = MODELS_DIR / "bert_complaint_classifier"
TRIAGE_CONFIG_PATH = MODELS_DIR / "triage_config.json"

# ---------- متغيرات البيئة ----------
load_dotenv(ROOT_DIR / ".env")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

# ---------- Gemini ----------
MODEL_NAMES = list(dict.fromkeys(
    m for m in [os.environ.get("RAG_LLM_MODEL"), "gemini-3.5-flash-lite", "gemini-3.8-flash"] if m
))
REQUEST_TIMEOUT_MS = 20000
MAX_RETRIES = 1
RETRY_DELAY = 1
MIN_INTERVAL = float(os.environ.get("RAG_MIN_INTERVAL", "0"))
MAX_OUTPUT_TOKENS = 1024

# ---------- الاسترجاع (RAG) ----------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
SOURCES_SHOWN = 3
CHUNK_SIZE = 150
CHUNK_OVERLAP = 30
HYBRID_THRESHOLD = 0.20

# ---------- التصنيف (ML) ----------
BERT_MAX_LENGTH = 64
BERT_THRESHOLD = 0.70        # الحد الأدنى لعرض فئة المصنّف كما هي
BERT_LOW_THRESHOLD = 0.50    # ثقة منخفضة جداً: نحتاج RAG للحكم

# ---------- نموذج التصنيف على Hugging Face ----------
HF_MODEL_REPO = "AbdalrahmanGhanam/bert-complaint-classifier"
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None

# ---------- عام ----------
VERBOSE = os.environ.get("RAG_VERBOSE", "0") == "1"

ABSTAIN_MSG = (
    "I don't have enough information to answer that question. "
    "Please contact a human agent for further assistance."
)