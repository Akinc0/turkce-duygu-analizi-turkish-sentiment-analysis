"""5. ADIM — BERTürk fine-tuning (dbmdz/bert-base-turkish-cased, Apple MPS).

BERT kendi alt-kelime tokenizer'ını kullandığı için HAM metin ('text') ile eğitilir.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import DATA_PROC, MODELS, LABEL2ID, ID2LABEL, LABELS, BERT_MODEL
from utils import compute_metrics, save_result, plot_confusion, full_report

MAX_LEN = 128
EPOCHS = 2
BATCH = 16
LR = 2e-5


def get_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


class ReviewDS(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok(list(texts), truncation=True, padding="max_length",
                       max_length=MAX_LEN, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()}, self.labels[i]


def main():
    device = get_device()
    print(f">> Cihaz: {device}")
    torch.manual_seed(42)

    train = pd.read_csv(DATA_PROC / "train.csv").dropna(subset=["text"])
    test = pd.read_csv(DATA_PROC / "test.csv").dropna(subset=["text"])
    y_train = train["label"].map(LABEL2ID).values
    y_test = test["label"].map(LABEL2ID).values

    print(f">> Tokenizer & model yükleniyor: {BERT_MODEL}")
    tok = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL, num_labels=3,
        id2label={i: l for i, l in ID2LABEL.items()},
        label2id=LABEL2ID,
    ).to(device)

    train_loader = DataLoader(ReviewDS(train["text"], y_train, tok), batch_size=BATCH, shuffle=True)
    test_loader = DataLoader(ReviewDS(test["text"], y_test, tok), batch_size=32, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=total_steps)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for step, (batch, yb) in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            yb = yb.to(device)
            opt.zero_grad()
            out = model(**batch, labels=yb)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            running += out.loss.item()
            if step % 100 == 0:
                print(f"   Epoch {epoch}  adım {step}/{len(train_loader)}  loss={running/step:.4f}")

        # değerlendirme
        model.eval()
        preds = []
        with torch.no_grad():
            for batch, yb in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds.append(logits.argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        acc = (preds == y_test).mean()
        print(f">> Epoch {epoch} bitti — test_acc={acc:.4f}")

    m = compute_metrics(y_test, preds)
    rep = full_report(y_test, preds)
    print(rep)
    save_result("BERTurk", m, rep)
    plot_confusion(y_test, preds, "BERTurk")

    out_dir = MODELS / "berturk"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f">> Kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
