"""Proje genelinde paylaşılan ayarlar ve yollar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

for _p in (DATA_RAW, DATA_PROC, MODELS, OUTPUTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Etiketler — proje 3 sınıflı: Olumlu / Olumsuz / Nötr
LABELS = ["Olumsuz", "Nötr", "Olumlu"]          # index 0,1,2
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

# Hugging Face üzerindeki Türkçe duygu veri seti (Trendyol e-ticaret yorumları, 3 sınıf)
HF_DATASET = "winvoker/turkish-sentiment-analysis-dataset"

# İngilizce etiketleri Türkçe sınıflara eşle
SRC_LABEL_MAP = {
    "Negative": "Olumsuz",
    "Notr": "Nötr",
    "Positive": "Olumlu",
}

# Eğitimi makul tutmak için sınıf başına örnek sınırı (dengeli alt-örnekleme)
MAX_PER_CLASS = 8000
RANDOM_STATE = 42

# BERTürk modeli
BERT_MODEL = "dbmdz/bert-base-turkish-cased"
