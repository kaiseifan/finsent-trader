"""Model 2: a bidirectional LSTM over word embeddings.

Unlike the TF-IDF model it reads the tweet in order, so "not going up" and
"going up" look different to it. The embeddings start random and are learned
from the labelled tweets alone, which is the model's main handicap on a
dataset this small.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..text import tokenize
from .common import pick_device, set_seed

PAD, UNK = 0, 1


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(4 * hidden, n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids != PAD  # [batch, time]
        lengths = mask.sum(dim=1).cpu()
        x = self.dropout(self.embedding(ids))
        # Packing tells the LSTM where each tweet really ends, so it does not
        # read padding.
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))  # [batch, time, 2*hidden]
        # Summarise the sequence two ways and let the classifier use both:
        # the average state and the strongest state per dimension.
        m = mask.unsqueeze(-1)
        mean = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        peak = out.masked_fill(~m, float("-inf")).max(dim=1).values
        return self.head(self.dropout(torch.cat([mean, peak], dim=1)))


class LSTMSentiment:
    name = "lstm"

    def __init__(
        self,
        emb_dim: int = 128,
        hidden: int = 128,
        dropout: float = 0.5,
        lr: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 20,
        patience: int = 3,
        min_freq: int = 2,
        max_len: int = 64,
        seed: int = 13,
        device: str | None = None,
    ):
        self.hp = dict(emb_dim=emb_dim, hidden=hidden, dropout=dropout, max_len=max_len)
        self.lr, self.batch_size, self.max_epochs, self.patience = lr, batch_size, max_epochs, patience
        self.min_freq, self.seed = min_freq, seed
        self.device = pick_device(device)
        self.vocab: dict[str, int] = {}
        self.labels: list[str] = []
        self.net: BiLSTMClassifier | None = None

    # ---- text -> padded id tensor ------------------------------------------
    def _encode(self, texts) -> list[list[int]]:
        max_len = self.hp["max_len"]
        out = []
        for text in texts:
            ids = [self.vocab.get(tok, UNK) for tok in tokenize(text)[:max_len]]
            out.append(ids or [UNK])  # never hand the LSTM an empty sequence
        return out

    def _batch(self, seqs: list[list[int]]) -> torch.Tensor:
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
        return ids.to(self.device)

    # ---- training ----------------------------------------------------------
    def fit(self, train, val, labels: list[str]) -> list[dict]:
        set_seed(self.seed)
        self.labels = list(labels)

        counts = Counter(tok for text in train["text"] for tok in tokenize(text))
        kept = [tok for tok, c in counts.most_common() if c >= self.min_freq]
        self.vocab = {"<pad>": PAD, "<unk>": UNK, **{tok: i + 2 for i, tok in enumerate(kept)}}

        self.net = BiLSTMClassifier(len(self.vocab), n_classes=len(labels), **self._net_hp()).to(self.device)
        optim = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        x_train, y_train = self._encode(train["text"]), train["label"].to_numpy()
        rng = np.random.default_rng(self.seed)
        history, best_f1, best_state, stale = [], -1.0, None, 0
        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            order, total = rng.permutation(len(x_train)), 0.0
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                logits = self.net(self._batch([x_train[i] for i in idx]))
                loss = loss_fn(logits, torch.as_tensor(y_train[idx], device=self.device))
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optim.step()
                total += loss.item() * len(idx)

            val_f1 = f1_score(val["label"], self.predict_proba(val["text"]).argmax(axis=1), average="macro")
            history.append({"epoch": epoch, "train_loss": total / len(order), "val_macro_f1": float(val_f1)})
            print(f"  [lstm] epoch {epoch:>2}  train loss {total / len(order):.4f}  val macro-F1 {val_f1:.4f}")

            # Early stopping: keep the weights from the best validation epoch.
            if val_f1 > best_f1:
                best_f1, best_state, stale = val_f1, copy.deepcopy(self.net.state_dict()), 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return history

    def _net_hp(self) -> dict:
        return {k: self.hp[k] for k in ("emb_dim", "hidden", "dropout")}

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 512) -> np.ndarray:
        self.net.eval()
        seqs = self._encode(list(texts))
        # Batch tweets of similar length together (less padding), then undo the sort.
        order = np.argsort([len(s) for s in seqs], kind="stable")
        proba = np.zeros((len(seqs), len(self.labels)), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            logits = self.net(self._batch([seqs[i] for i in idx]))
            proba[idx] = torch.softmax(logits, dim=1).cpu().numpy()
        return proba

    # ---- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), directory / "weights.pt")
        meta = {"hp": self.hp, "labels": self.labels, "vocab": self.vocab}
        (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))

    @classmethod
    def load(cls, directory: str | Path, device: str | None = None) -> "LSTMSentiment":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        model = cls(device=device, **meta["hp"])
        model.vocab, model.labels = meta["vocab"], meta["labels"]
        model.net = BiLSTMClassifier(len(model.vocab), n_classes=len(model.labels), **model._net_hp()).to(model.device)
        model.net.load_state_dict(torch.load(directory / "weights.pt", map_location=model.device, weights_only=True))
        return model
