import os
from dotenv import load_dotenv
load_dotenv()

# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Data paths
DATA_CSV = os.path.join("data", "high_demand_inventory_dataset.csv")

# Vector store (TF-IDF)
VSTORE_DIR = os.path.join("vectorstore")
TFIDF_VECT_PATH = os.path.join(VSTORE_DIR, "tfidf_vectorizer.pkl")
TFIDF_MATRIX_PATH = os.path.join(VSTORE_DIR, "tfidf_matrix.npz")
DOCS_JSON = os.path.join(VSTORE_DIR, "docs.json")

# ML artifacts
MODELS_DIR = "models"
DEMAND_MODEL_PATH = os.path.join(MODELS_DIR, "demand_model.pkl")
FEATURES_JSON = os.path.join(MODELS_DIR, "feature_columns.json")

os.makedirs(VSTORE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
