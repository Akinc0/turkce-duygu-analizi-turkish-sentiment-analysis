"""1. ADIM — Veri setini indir.

Kaynak: Hugging Face `winvoker/turkish-sentiment-analysis-dataset`
(Trendyol e-ticaret yorumları, 3 sınıf: Positive / Negative / Notr).
Kaggle 'Turkish Product Reviews' ile birebir aynı yapıda, herkese açık.
"""
import pandas as pd
from datasets import load_dataset

from config import DATA_RAW, SRC_LABEL_MAP, HF_DATASET, MAX_PER_CLASS, RANDOM_STATE, LABELS


def main():
    print(f">> Hugging Face'ten indiriliyor: {HF_DATASET}")
    ds = load_dataset(HF_DATASET)
    print("   Mevcut split'ler:", list(ds.keys()))

    frames = []
    for split in ds.keys():
        df = ds[split].to_pandas()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(f"   Ham toplam örnek: {len(df):,}")
    print("   Sütunlar:", list(df.columns))

    # Sütun isimlerini normalize et (text, label)
    text_col = "text" if "text" in df.columns else df.columns[0]
    label_col = "label" if "label" in df.columns else df.columns[1]
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label_src"})

    # Etiketleri Türkçeye çevir
    df["label"] = df["label_src"].map(SRC_LABEL_MAP)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 1]
    df = df.drop_duplicates(subset=["text"])

    print("\n   Etiket dağılımı (ham):")
    print(df["label"].value_counts())

    # Dengeli alt-örnekleme: sınıf başına en fazla MAX_PER_CLASS
    parts = []
    for lab in LABELS:
        sub = df[df["label"] == lab]
        parts.append(sub.sample(min(len(sub), MAX_PER_CLASS), random_state=RANDOM_STATE))
    balanced = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1, random_state=RANDOM_STATE)  # karıştır
        .reset_index(drop=True)
    )

    print("\n   Etiket dağılımı (dengeli):")
    print(balanced["label"].value_counts())

    out = DATA_RAW / "reviews_raw.csv"
    balanced[["text", "label"]].to_csv(out, index=False)
    print(f"\n>> Kaydedildi: {out}  ({len(balanced):,} örnek)")


if __name__ == "__main__":
    main()
