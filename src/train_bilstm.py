"""4. ADIM — Bi-LSTM (Bidirectional LSTM) eğitimi (PyTorch, Apple MPS)."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import DATA_PROC, MODELS, LABEL2ID
from bilstm_model import Vocab, BiLSTMClassifier
from utils import compute_metrics, save_result, plot_confusion, full_report

MAX_LEN = 60
EPOCHS = 8
BATCH = 64
LR = 1e-3


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(texts, labels, vocab, shuffle):
    X = torch.tensor([vocab.encode(t, MAX_LEN) for t in texts], dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)
    return DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=shuffle)


def main():
    device = get_device()
    print(f">> Cihaz: {device}")
    torch.manual_seed(42)

    train = pd.read_csv(DATA_PROC / "train.csv").dropna(subset=["clean_text"])
    test = pd.read_csv(DATA_PROC / "test.csv").dropna(subset=["clean_text"])
    y_train = train["label"].map(LABEL2ID).values
    y_test = test["label"].map(LABEL2ID).values

    vocab = Vocab.build(train["clean_text"].tolist(), min_freq=2)
    print(f">> Sözlük boyutu: {len(vocab):,}")
    vocab.save(MODELS / "bilstm_vocab.json")

    train_loader = make_loader(train["clean_text"].tolist(), y_train, vocab, True)
    test_loader = make_loader(test["clean_text"].tolist(), y_test, vocab, False)

    model = BiLSTMClassifier(len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = torch.nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        # değerlendirme
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, yb in test_loader:
                out = model(xb.to(device))
                preds.append(out.argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        acc = (preds == y_test).mean()
        print(f"   Epoch {epoch}/{EPOCHS}  loss={total/len(train_loader.dataset):.4f}  test_acc={acc:.4f}")

    # son değerlendirme
    m = compute_metrics(y_test, preds)
    rep = full_report(y_test, preds)
    print(rep)
    save_result("Bi-LSTM", m, rep)
    plot_confusion(y_test, preds, "Bi-LSTM")

    torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab)},
               MODELS / "bilstm.pt")
    print(">> Kaydedildi: models/bilstm.pt")


if __name__ == "__main__":
    main()
