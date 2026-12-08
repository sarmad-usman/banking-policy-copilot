from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()
ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "documents"
EVAL_FILE = ROOT / "data" / "evaluation" / "evaluation_questions.json"
CHROMA_DIR = ROOT / "storage" / "chroma"
MANIFEST = ROOT / "storage" / "manifest.json"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "extractive").lower()
ABSTENTION_THRESHOLD = float(os.getenv("ABSTENTION_THRESHOLD", "0.20"))
