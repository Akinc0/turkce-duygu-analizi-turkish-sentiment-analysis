"""Bi-LSTM model tanımı + sözlük/kodlama yardımcıları.
Hem eğitim hem de dashboard tarafından import edilir.
"""
import json
import re
import torch
import torch.nn as nn

PAD, UNK = "<pad>", "<unk>"


def simple_tokens(clean_text: str):
    return str(clean_text).split()


class Vocab:
    def __init__(self, stoi: dict):
        self.stoi = stoi
        self.itos = {i: s for s, i in stoi.items()}

    @classmethod
    def build(cls, texts, min_freq=2, max_size=30000):
        from collections import Counter
        c = Counter()
        for t in texts:
            c.update(simple_tokens(t))
        stoi = {PAD: 0, UNK: 1}
        for word, freq in c.most_common(max_size):
            if freq < min_freq:
                break
            stoi[word] = len(stoi)
        return cls(stoi)

    def encode(self, text, max_len=60):
        ids = [self.stoi.get(tok, 1) for tok in simple_tokens(text)][:max_len]
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.stoi)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stoi, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden=128, num_classes=3,
                 num_layers=2, dropout=0.4, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden, num_layers=num_layers, batch_first=True,
            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        emb = self.embedding(x)                 # (B, L, E)
        out, _ = self.lstm(emb)                 # (B, L, 2H)
        # maskeli ortalama havuzlama (pad'leri yok say)
        mask = (x != 0).unsqueeze(-1).float()
        summed = (out * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-6)
        pooled = summed / counts
        return self.fc(self.dropout(pooled))
