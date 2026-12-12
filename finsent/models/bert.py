"""Model 3: fine-tuned BERT.

Starts from a network pre-trained on a large general corpus and adjusts all
of its weights on the labelled tweets. `model_name` can be any BERT-style
checkpoint on the Hugging Face hub ("bert-base-uncased", "ProsusAI/finbert",
"distilbert-base-uncased", ...) or a local directory.
"""
from __future__ import annotations

import contextlib
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .common import pick_device, set_seed


def _cpu_has_bf16() -> bool:
    """Recent Intel/AMD server CPUs can run bfloat16 natively, which makes
    BERT several times faster on CPU. Linux exposes the capability flags."""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return "amx_bf16" in flags or "avx512_bf16" in flags


def _autocast_dtype(device: torch.device, amp: str):
    """Mixed precision: half-width floats for speed where the hardware supports it."""
    if amp == "off":
        return None
    if device.type == "cuda":
        return torch.float16
    if device.type == "cpu" and (amp == "on" or _cpu_has_bf16()):
        return torch.bfloat16
    return None


class BertSentiment:
    name = "bert"

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        lr: float = 2e-5,
        epochs: int = 3,
        batch_size: int = 32,
        max_len: int = 64,
        weight_decay: float = 0.01,
        warmup_frac: float = 0.1,
        amp: str = "auto",
        seed: int = 13,
        device: str | None = None,
    ):
        self.model_name, self.lr, self.epochs, self.batch_size = model_name, lr, epochs, batch_size
        self.max_len, self.weight_decay, self.warmup_frac, self.seed = max_len, weight_decay, warmup_frac, seed
        self.device = pick_device(device)
        self.amp_dtype = _autocast_dtype(self.device, amp)
        self.labels: list[str] = []
        self.tokenizer = None
        self.model = None

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def _encode(self, texts) -> list[list[int]]:
        return self.tokenizer(list(texts), truncation=True, max_length=self.max_len)["input_ids"]

    def _batch(self, seqs: list[list[int]]) -> dict[str, torch.Tensor]:
        """Pad a list of token-id lists to the longest one in the batch."""
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}

    # ---- training ----------------------------------------------------------
    def fit(self, train, val, labels: list[str]) -> list[dict]:
        set_seed(self.seed)
        self.labels = list(labels)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={name: i for i, name in enumerate(labels)},
            ignore_mismatched_sizes=True,  # lets you start from a checkpoint that already has a different head
        ).to(self.device)
        print(f"  [bert] {self.model_name} on {self.device}, mixed precision: {self.amp_dtype or 'off'}")

        # Standard BERT fine-tuning recipe: AdamW, no weight decay on biases
        # and LayerNorm, learning rate warmed up then decayed linearly to zero.
        no_decay = ("bias", "LayerNorm.weight")
        params = list(self.model.named_parameters())
        optim = torch.optim.AdamW(
            [
                {"params": [p for n, p in params if not n.endswith(no_decay)], "weight_decay": self.weight_decay},
                {"params": [p for n, p in params if n.endswith(no_decay)], "weight_decay": 0.0},
            ],
            lr=self.lr,
        )
        x_train, y_train = self._encode(train["text"]), torch.tensor(train["label"].tolist())
        steps_per_epoch = int(np.ceil(len(x_train) / self.batch_size))
        total_steps = steps_per_epoch * self.epochs
        sched = get_linear_schedule_with_warmup(optim, int(self.warmup_frac * total_steps), total_steps)
        scaler = torch.amp.GradScaler(enabled=self.amp_dtype == torch.float16)  # only float16 needs loss scaling

        rng = np.random.default_rng(self.seed)
        history, best_f1, best_state, t0 = [], -1.0, None, time.time()
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            order, total = rng.permutation(len(x_train)), 0.0
            for step, start in enumerate(range(0, len(order), self.batch_size), start=1):
                idx = order[start : start + self.batch_size]
                with self._autocast():
                    logits = self.model(**self._batch([x_train[i] for i in idx])).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), y_train[idx].to(self.device))
                optim.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                total += loss.item() * len(idx)
                if step % 50 == 0 or step == steps_per_epoch:
                    print(
                        f"  [bert] epoch {epoch} step {step}/{steps_per_epoch}"
                        f"  loss {total / min(step * self.batch_size, len(order)):.4f}  ({time.time() - t0:.0f}s)",
                        flush=True,
                    )

            val_f1 = f1_score(val["label"], self.predict_proba(val["text"]).argmax(axis=1), average="macro")
            history.append({"epoch": epoch, "train_loss": total / len(order), "val_macro_f1": float(val_f1)})
            print(f"  [bert] epoch {epoch}  train loss {total / len(order):.4f}  val macro-F1 {val_f1:.4f}", flush=True)
            if val_f1 > best_f1:  # keep the best epoch, as for the LSTM
                best_f1 = val_f1
                best_state = copy.deepcopy({k: v.cpu() for k, v in self.model.state_dict().items()})
        self.model.load_state_dict(best_state)
        return history

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 128) -> np.ndarray:
        self.model.eval()
        seqs = self._encode(texts)
        # Score tweets of similar length together so short ones are not padded
        # up to the longest tweet in the dataset; undo the sort at the end.
        order = np.argsort([len(s) for s in seqs], kind="stable")
        proba = np.zeros((len(seqs), len(self.labels)), dtype=np.float32)
        t0 = time.time()
        for n_done, start in enumerate(range(0, len(order), batch_size), start=1):
            idx = order[start : start + batch_size]
            with self._autocast():
                logits = self.model(**self._batch([seqs[i] for i in idx])).logits
            proba[idx] = torch.softmax(logits.float(), dim=1).cpu().numpy()
            if n_done % 100 == 0:
                print(f"  [bert] scored {start + len(idx):,}/{len(seqs):,} ({time.time() - t0:.0f}s)", flush=True)
        return proba

    # ---- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        meta = {"labels": self.labels, "max_len": self.max_len, "base_model": self.model_name}
        (directory / "finsent_meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: str | Path, device: str | None = None, amp: str = "auto") -> "BertSentiment":
        directory = Path(directory)
        meta = json.loads((directory / "finsent_meta.json").read_text())
        model = cls(model_name=meta["base_model"], max_len=meta["max_len"], amp=amp, device=device)
        model.labels = meta["labels"]
        model.tokenizer = AutoTokenizer.from_pretrained(directory)
        model.model = AutoModelForSequenceClassification.from_pretrained(directory).to(model.device)
        return model
