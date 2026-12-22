"""Tüm pipeline'ı sırayla çalıştırır: indir → ön işle → 5 model → SHAP global."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("Veri indirme", "download_data.py"),
    ("Ön işleme (Zemberek)", "preprocess.py"),
    ("Klasik modeller (LR/RF/XGBoost)", "train_classical.py"),
    ("Bi-LSTM", "train_bilstm.py"),
    ("BERTürk fine-tuning", "train_bert.py"),
    ("SHAP global figürleri", "xai.py"),
]


def main():
    for i, (title, script) in enumerate(STEPS, 1):
        print(f"\n{'='*60}\n[{i}/{len(STEPS)}] {title}  ->  {script}\n{'='*60}")
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=str(HERE))
        if r.returncode != 0:
            print(f"!! {script} hata ile durdu (kod {r.returncode}).")
            sys.exit(r.returncode)
    print("\n✓ Tüm pipeline tamamlandı. Dashboard: streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
