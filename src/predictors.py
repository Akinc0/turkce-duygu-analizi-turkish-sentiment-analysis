"""Tüm modeller için ortak tahmin arayüzü.

Her predictor: .predict_proba(list[str]) -> np.ndarray shape (n, 3)
Girdi HER ZAMAN ham (işlenmemiş) kullanıcı metnidir; ön işleme içeride yapılır.
Bu sayede LIME ve SHAP tek bir fonksiyonla tüm modelleri açıklayabilir.
"""
import os
# PyTorch (MPS) + XGBoost libomp çakışması (macOS segfault) önlemi — importlardan önce
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
from functools import lru_cache

import joblib
import numpy as np

from config import MODELS, LABELS, LABEL2ID, BERT_MODEL
from preprocess import preprocess_text  # ham -> temiz+lemmatize (Zemberek)


# ----------------- Klasik modeller (TF-IDF) -----------------
class SklearnPredictor:
    def __init__(self, model_name: str):
        self.vectorizer = joblib.load(MODELS / "tfidf_vectorizer.joblib")
        self.model = joblib.load(MODELS / f"{model_name}.joblib")
        # MPS başlatıldıktan sonra fork çökmesini önle: tahmini tek süreçte yap
        # (RandomForest.predict aksi halde loky ile alt-süreç fork eder)
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        self.name = model_name

    def predict_proba(self, texts):
        cleaned = [preprocess_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned)
        return self.model.predict_proba(X)


# ----------------- Bi-LSTM -----------------
class BiLSTMPredictor:
    def __init__(self):
        import torch
        from bilstm_model import Vocab, BiLSTMClassifier
        self.torch = torch
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.vocab = Vocab.load(MODELS / "bilstm_vocab.json")
        ckpt = torch.load(MODELS / "bilstm.pt", map_location=self.device)
        self.model = BiLSTMClassifier(ckpt["vocab_size"]).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.name = "Bi-LSTM"

    def predict_proba(self, texts):
        torch = self.torch
        cleaned = [preprocess_text(t) for t in texts]
        X = torch.tensor([self.vocab.encode(t, 60) for t in cleaned], dtype=torch.long).to(self.device)
        with torch.no_grad():
            logits = self.model(X)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs


# ----------------- BERTürk -----------------
class BertPredictor:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        path = MODELS / "berturk"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device)
        self.model.eval()
        self.name = "BERTurk"

    def predict_proba(self, texts):
        torch = self.torch
        probs_all = []
        for i in range(0, len(texts), 32):
            batch = list(texts[i:i + 32])
            enc = self.tok(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs_all)


_REGISTRY = {
    "LojistikRegresyon": lambda: SklearnPredictor("LojistikRegresyon"),
    "RandomForest": lambda: SklearnPredictor("RandomForest"),
    "XGBoost": lambda: SklearnPredictor("XGBoost"),
    "Bi-LSTM": BiLSTMPredictor,
    "BERTurk": BertPredictor,
}


@lru_cache(maxsize=None)
def get_predictor(name: str):
    return _REGISTRY[name]()


def available_models():
    avail = []
    for name in _REGISTRY:
        if name in ("LojistikRegresyon", "RandomForest", "XGBoost"):
            if (MODELS / f"{name}.joblib").exists():
                avail.append(name)
        elif name == "Bi-LSTM" and (MODELS / "bilstm.pt").exists():
            avail.append(name)
        elif name == "BERTurk" and (MODELS / "berturk").exists():
            avail.append(name)
    return avail


def predict_label(name: str, text: str):
    probs = get_predictor(name).predict_proba([text])[0]
    idx = int(np.argmax(probs))
    return LABELS[idx], probs
