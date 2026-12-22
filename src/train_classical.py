"""3. ADIM — Klasik modeller: Lojistik Regresyon, Random Forest, XGBoost.

TF-IDF vektörleştirme + 3 model. Modeller ve vektörleştirici diske kaydedilir,
metrikler outputs/metrics.json'a yazılır.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config import DATA_PROC, MODELS, LABEL2ID, LABELS
from utils import compute_metrics, save_result, plot_confusion, full_report


def main():
    train = pd.read_csv(DATA_PROC / "train.csv")
    test = pd.read_csv(DATA_PROC / "test.csv")
    train = train.dropna(subset=["clean_text"])
    test = test.dropna(subset=["clean_text"])

    y_train = train["label"].map(LABEL2ID).values
    y_test = test["label"].map(LABEL2ID).values

    # ----- TF-IDF -----
    print(">> TF-IDF vektörleştiriliyor...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train["clean_text"])
    X_test = vectorizer.transform(test["clean_text"])
    print(f"   Özellik matrisi: {X_train.shape}")
    joblib.dump(vectorizer, MODELS / "tfidf_vectorizer.joblib")

    models = {
        "LojistikRegresyon": LogisticRegression(
            max_iter=1000, C=5.0, class_weight="balanced", n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=None, n_jobs=-1, random_state=42,
            class_weight="balanced",
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=8, learning_rate=0.2,
            subsample=0.9, colsample_bytree=0.8, tree_method="hist",
            objective="multi:softprob", num_class=3, n_jobs=-1,
            eval_metric="mlogloss", random_state=42,
        ),
    }

    for name, model in models.items():
        print(f"\n>> {name} eğitiliyor...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        m = compute_metrics(y_test, y_pred)
        rep = full_report(y_test, y_pred)
        print(rep)
        save_result(name, m, rep)
        plot_confusion(y_test, y_pred, name)
        joblib.dump(model, MODELS / f"{name}.joblib")
        print(f"   Kaydedildi: models/{name}.joblib")


if __name__ == "__main__":
    main()
