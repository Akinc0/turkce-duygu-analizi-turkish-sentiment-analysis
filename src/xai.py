"""6. ADIM — Açıklanabilir YZ (XAI): LIME + SHAP.

- LIME: tek bir yorum için, seçilen modelin kararını kelime ağırlıklarıyla
  YEREL olarak açıklar (model-bağımsız).
- SHAP: TF-IDF + Lojistik Regresyon üzerinde LinearExplainer ile GLOBAL kelime
  etkilerini; ayrıca Text masker ile tek örnek için yerel SHAP değerlerini hesaplar.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import LABELS, FIGURES
from predictors import get_predictor


# --------------------------- LIME ---------------------------
def lime_explain(model_name: str, text: str, num_features: int = 10, num_samples: int = None):
    from lime.lime_text import LimeTextExplainer
    predictor = get_predictor(model_name)

    # BERT/Bi-LSTM yavaş → daha az örnek; klasik modeller hızlı → daha çok örnek
    if num_samples is None:
        num_samples = 600 if model_name in ("BERTurk", "Bi-LSTM") else 2500

    proba = predictor.predict_proba([text])[0]
    pred_idx = int(np.argmax(proba))

    explainer = LimeTextExplainer(class_names=LABELS)
    exp = explainer.explain_instance(
        text, predictor.predict_proba,
        num_features=num_features, labels=[pred_idx], num_samples=num_samples,
    )
    weights = exp.as_list(label=pred_idx)  # [(kelime, ağırlık), ...]
    return {
        "pred_label": LABELS[pred_idx],
        "pred_idx": pred_idx,
        "proba": proba,
        "weights": weights,
    }


def lime_bar_figure(weights, pred_label):
    words = [w for w, _ in weights][::-1]
    vals = [v for _, v in weights][::-1]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in vals]
    fig, ax = plt.subplots(figsize=(6, max(3, 0.45 * len(words))))
    ax.barh(words, vals, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"LIME — '{pred_label}' kararına kelime katkıları")
    ax.set_xlabel("← olumsuz katkı      ağırlık      olumlu katkı →")
    fig.tight_layout()
    return fig


# --------------------------- SHAP (global, LR) ---------------------------
def shap_global_logreg(n_sample: int = 2000, top_k: int = 15, save: bool = True):
    """TF-IDF + LojistikRegresyon üzerinde global kelime önemleri (Shapley)."""
    import shap
    import joblib
    import pandas as pd
    from config import MODELS, DATA_PROC

    vectorizer = joblib.load(MODELS / "tfidf_vectorizer.joblib")
    model = joblib.load(MODELS / "LojistikRegresyon.joblib")
    test = pd.read_csv(DATA_PROC / "test.csv").dropna(subset=["clean_text"])
    sample = test["clean_text"].sample(min(n_sample, len(test)), random_state=42)
    X = vectorizer.transform(sample)
    feat_names = np.array(vectorizer.get_feature_names_out())

    explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X)  # liste (her sınıf) veya (n, f, c)

    # shap_values'i (n_class) listesine normalize et
    if isinstance(shap_values, list):
        sv_list = shap_values
    else:  # (n, f, c)
        sv_list = [shap_values[:, :, c] for c in range(shap_values.shape[2])]

    top_words = {}
    figs = []
    for c, label in enumerate(LABELS):
        mean_abs = np.abs(sv_list[c]).mean(axis=0)
        mean_signed = np.asarray(sv_list[c]).mean(axis=0)
        idx = np.argsort(mean_abs)[::-1][:top_k]
        words = feat_names[idx]
        vals = mean_signed[idx]
        top_words[label] = list(zip(words.tolist(), vals.tolist()))

        order = np.argsort(vals)
        fig, ax = plt.subplots(figsize=(6, 5))
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in vals[order]]
        ax.barh(words[order], vals[order], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"SHAP Global — '{label}' sınıfında en etkili kelimeler")
        ax.set_xlabel("Ortalama SHAP değeri (sınıfa katkı)")
        fig.tight_layout()
        if save:
            out = FIGURES / f"shap_global_{label}.png"
            fig.savefig(out, dpi=130)
        figs.append(fig)
    return top_words, figs


# --------------------------- SHAP (yerel, metin) ---------------------------
def shap_local_text(model_name: str, text: str, max_evals: int = 300):
    """Tek bir yorum için kelime bazlı yerel SHAP değerleri (Text masker)."""
    import shap
    predictor = get_predictor(model_name)
    proba = predictor.predict_proba([text])[0]
    pred_idx = int(np.argmax(proba))

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(
        predictor.predict_proba, masker, output_names=LABELS,
    )
    sv = explainer([text], max_evals=max_evals, silent=True)
    # tahmin edilen sınıf için kelime katkıları
    words = sv.data[0]
    vals = sv.values[0][:, pred_idx]
    pairs = [(w.strip(), float(v)) for w, v in zip(words, vals) if w.strip()]
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    return {"pred_label": LABELS[pred_idx], "pred_idx": pred_idx, "proba": proba, "pairs": pairs}


if __name__ == "__main__":
    # Global SHAP figürlerini üret
    print(">> SHAP global (LojistikRegresyon) hesaplanıyor...")
    tw, _ = shap_global_logreg()
    for label, words in tw.items():
        top = ", ".join(w for w, _ in words[:8])
        print(f"   [{label}] en etkili: {top}")
    print(f">> Figürler kaydedildi: {FIGURES}")
