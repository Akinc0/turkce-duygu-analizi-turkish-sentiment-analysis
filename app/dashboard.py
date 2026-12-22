"""7. ADIM — Streamlit Dashboard.

Müşteri Yorum Analiz Paneli:
- Kullanıcı metin girer → seçilen model duygu tahmini yapar
- LIME ile yerel açıklama (kelime bazlı katkılar)
- SHAP ile global ve yerel açıklama
- Tüm modellerin karşılaştırması

Çalıştırma:  streamlit run app/dashboard.py
"""
import os
# --- KRİTİK: ağır kütüphanelerden ÖNCE OpenMP ayarı ---
# PyTorch (MPS) ve XGBoost aynı süreçte kendi libomp'larını yükleyince macOS'ta
# segfault olur. Bu env değişkenleri çakışmayı önler. import'lardan önce gelmeli.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from config import LABELS, OUTPUTS, FIGURES
import predictors
import xai

st.set_page_config(page_title="Türkçe Yorum Analiz Paneli", page_icon="🛒", layout="wide")

LABEL_COLORS = {"Olumsuz": "#d62728", "Nötr": "#7f7f7f", "Olumlu": "#2ca02c"}
EXAMPLES = [
    "Kargo çok yavaştı ama ürün harika",
    "Ürün beklediğimden çok daha kaliteli, kesinlikle tavsiye ederim.",
    "Berbat bir deneyim, para tuzağı, asla almayın.",
    "Ürün geldi, kutusu biraz ezikti ama içi sağlamdı.",
    "Fiyatına göre idare eder, ne iyi ne kötü.",
]


@st.cache_resource(show_spinner="Model yükleniyor...")
def load_predictor(name):
    return predictors.get_predictor(name)


@st.cache_data
def load_metrics():
    p = OUTPUTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


def proba_figure(proba):
    fig = go.Figure(go.Bar(
        x=[round(float(p) * 100, 1) for p in proba], y=LABELS, orientation="h",
        marker_color=[LABEL_COLORS[l] for l in LABELS],
        text=[f"%{p*100:.1f}" for p in proba], textposition="auto",
    ))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Olasılık (%)", xaxis_range=[0, 100])
    return fig


def lime_plotly(weights, pred_label):
    weights = weights[::-1]
    words = [w for w, _ in weights]
    vals = [v for _, v in weights]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in vals]
    fig = go.Figure(go.Bar(x=vals, y=words, orientation="h", marker_color=colors,
                           text=[f"{v:+.3f}" for v in vals], textposition="auto"))
    fig.update_layout(height=max(260, 42 * len(words)), margin=dict(l=10, r=10, t=30, b=10),
                      title=f"LIME — '{pred_label}' kararına kelime katkıları",
                      xaxis_title="← karşı katkı    |    lehte katkı →")
    return fig


# ============================ ARAYÜZ ============================
st.title("🛒 E-Ticaret Müşteri Yorum Analiz Paneli")
st.caption("Türkçe yorumların duygu analizi + Açıklanabilir YZ (LIME & SHAP) — BERTürk, Bi-LSTM, XGBoost, RF, Lojistik Regresyon")

available = predictors.available_models()
if not available:
    st.error("Eğitilmiş model bulunamadı. Önce src/ altındaki eğitim betiklerini çalıştırın.")
    st.stop()

with st.sidebar:
    st.header("⚙️ Ayarlar")
    pretty = {"LojistikRegresyon": "Lojistik Regresyon", "RandomForest": "Random Forest",
              "XGBoost": "XGBoost", "Bi-LSTM": "Bi-LSTM", "BERTurk": "BERTürk"}
    model_name = st.selectbox("Model seçin", available,
                              format_func=lambda x: pretty.get(x, x),
                              index=len(available) - 1)
    xai_method = st.radio("Açıklama yöntemi", ["LIME (yerel)", "SHAP (yerel)"])
    st.divider()
    st.markdown("**Örnek yorumlar**")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex_{ex[:15]}", use_container_width=True):
            st.session_state["text"] = ex

tab1, tab2, tab3 = st.tabs(["🔍 Analiz & Açıklama", "📊 Model Karşılaştırma", "🌍 SHAP Global"])

# ---------------- TAB 1: Analiz ----------------
with tab1:
    text = st.text_area("Yorum metnini girin:", height=120,
                        key="text", placeholder="Örn: Kargo çok yavaştı ama ürün harika")
    col_a, col_b = st.columns([1, 1])
    run = col_a.button("🚀 Analiz Et", type="primary", use_container_width=True)
    compare_all = col_b.button("⚖️ Tüm Modellerle Karşılaştır", use_container_width=True)

    if run and text.strip():
        with st.spinner("Tahmin yapılıyor..."):
            pred_label, proba = predictors.predict_label(model_name, text)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.subheader("Tahmin")
            st.markdown(f"### :{'red' if pred_label=='Olumsuz' else 'green' if pred_label=='Olumlu' else 'gray'}[{pred_label}]")
            st.plotly_chart(proba_figure(proba), use_container_width=True)
        with c2:
            st.subheader("Açıklama (XAI)")
            if xai_method.startswith("LIME"):
                with st.spinner("LIME açıklaması üretiliyor..."):
                    r = xai.lime_explain(model_name, text, num_features=10)
                st.plotly_chart(lime_plotly(r["weights"], r["pred_label"]), use_container_width=True)
                st.caption("🟢 Yeşil: kararı destekleyen kelimeler &nbsp;&nbsp; 🔴 Kırmızı: karşı çıkan kelimeler")
            else:
                with st.spinner("SHAP yerel açıklaması üretiliyor... (biraz sürebilir)"):
                    r = xai.shap_local_text(model_name, text, max_evals=300)
                pairs = r["pairs"][:12]
                st.plotly_chart(lime_plotly(pairs, r["pred_label"]), use_container_width=True)
                st.caption("Kelime bazlı SHAP katkıları (tahmin edilen sınıf için).")
    elif run:
        st.warning("Lütfen bir metin girin.")

    if compare_all and text.strip():
        st.subheader("Tüm modellerin tahmini")
        rows = []
        prog = st.progress(0.0)
        for i, m in enumerate(available):
            lab, pr = predictors.predict_label(m, text)
            rows.append({"Model": pretty.get(m, m), "Tahmin": lab,
                         "Olumsuz": f"%{pr[0]*100:.1f}", "Nötr": f"%{pr[1]*100:.1f}",
                         "Olumlu": f"%{pr[2]*100:.1f}"})
            prog.progress((i + 1) / len(available))
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ---------------- TAB 2: Karşılaştırma ----------------
with tab2:
    metrics = load_metrics()
    if not metrics:
        st.info("Metrik bulunamadı.")
    else:
        df = pd.DataFrame({
            "Model": [pretty.get(k, k) for k in metrics],
            "Doğruluk": [metrics[k]["accuracy"] for k in metrics],
            "F1 (macro)": [metrics[k]["f1_macro"] for k in metrics],
            "Kesinlik": [metrics[k]["precision_macro"] for k in metrics],
            "Duyarlılık": [metrics[k]["recall_macro"] for k in metrics],
        }).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)
        st.subheader("Performans Karşılaştırması")
        st.dataframe(df, use_container_width=True, hide_index=True)
        fig = go.Figure()
        fig.add_bar(name="Doğruluk", x=df["Model"], y=df["Doğruluk"])
        fig.add_bar(name="F1 (macro)", x=df["Model"], y=df["F1 (macro)"])
        fig.update_layout(barmode="group", yaxis_range=[0, 1], height=380,
                          yaxis_title="Skor", legend_title="Metrik")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Karışıklık Matrisleri")
        cols = st.columns(3)
        cm_files = sorted(FIGURES.glob("cm_*.png"))
        for i, f in enumerate(cm_files):
            cols[i % 3].image(str(f), use_container_width=True)

# ---------------- TAB 3: SHAP Global ----------------
with tab3:
    st.subheader("SHAP — Global Kelime Etkileri (Lojistik Regresyon + TF-IDF)")
    st.caption("Tüm test verisi üzerinde, her sınıf kararında global olarak en etkili kelimeler (Shapley değerleri).")
    shap_files = sorted(FIGURES.glob("shap_global_*.png"))
    if shap_files:
        cols = st.columns(len(shap_files))
        for c, f in zip(cols, shap_files):
            c.image(str(f), use_container_width=True)
    else:
        st.info("SHAP global figürleri bulunamadı. `python src/xai.py` çalıştırın.")
