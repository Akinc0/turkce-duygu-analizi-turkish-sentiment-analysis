"""Ortak yardımcılar: metrik hesaplama, görselleştirme, sonuç deposu."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)

from config import OUTPUTS, FIGURES, LABELS

RESULTS_PATH = OUTPUTS / "metrics.json"


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def save_result(model_name: str, metrics: dict, report: str = ""):
    data = {}
    if RESULTS_PATH.exists():
        data = json.loads(RESULTS_PATH.read_text())
    data[model_name] = {**metrics, "report": report}
    RESULTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"   [metrics] {model_name}: {metrics}")


def plot_confusion(y_true, y_pred, model_name: str, labels=LABELS):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    ax.set_title(f"Karışıklık Matrisi — {model_name}")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out = FIGURES / f"cm_{model_name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def full_report(y_true, y_pred, labels=LABELS):
    return classification_report(y_true, y_pred, target_names=labels, zero_division=0)
