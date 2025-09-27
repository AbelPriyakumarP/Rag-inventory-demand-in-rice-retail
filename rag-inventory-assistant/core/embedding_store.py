import json, os
import numpy as np
from typing import List, Dict, Tuple
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

from .config import TFIDF_VECT_PATH, TFIDF_MATRIX_PATH, DOCS_JSON

def build_or_load_tfidf(docs: List[Dict] = None) -> Tuple[TfidfVectorizer, sparse.csr_matrix, List[Dict]]:
    if os.path.exists(TFIDF_VECT_PATH) and os.path.exists(TFIDF_MATRIX_PATH) and os.path.exists(DOCS_JSON):
        vectorizer = joblib.load(TFIDF_VECT_PATH)
        matrix = sparse.load_npz(TFIDF_MATRIX_PATH)
        with open(DOCS_JSON, "r") as f:
            doclist = json.load(f)
        return vectorizer, matrix, doclist

    if docs is None:
        raise ValueError("No docs provided for first-time TF-IDF build.")

    texts = [d["text"] for d in docs]
    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1)
    matrix = vectorizer.fit_transform(texts)

    joblib.dump(vectorizer, TFIDF_VECT_PATH)
    sparse.save_npz(TFIDF_MATRIX_PATH, matrix)
    with open(DOCS_JSON, "w") as f:
        json.dump(docs, f)
    return vectorizer, matrix, docs

def load_tfidf():
    return build_or_load_tfidf(None)

def retrieve(query: str, k: int = 5):
    vectorizer, matrix, docs = load_tfidf()
    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, matrix).ravel()
    idx = np.argsort(-sims)[:k]
    return [(docs[i], float(sims[i])) for i in idx]
