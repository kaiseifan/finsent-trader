"""Offline fallback: build a local bert-base-uncased directory without huggingface.co.

You only need this if the machine you train on cannot reach the Hugging Face
hub (the normal path is simply `--bert-model bert-base-uncased`).

GitHub hosts a bert-base-uncased checkpoint inside the Detoxify project
(https://github.com/unitaryai/detoxify, Apache-2.0): its `original` model is
bert-base-uncased further trained on the Jigsaw toxic-comment data. This script
takes the encoder weights out of that checkpoint, throws the toxicity head
away, and writes a directory that `transformers` can load like any other model:

    curl -L -o toxic_original.ckpt \
      https://github.com/unitaryai/detoxify/releases/download/v0.1-alpha/toxic_original-c1212f89.ckpt
    curl -L -o vocab.txt \
      https://raw.githubusercontent.com/microsoft/SDNet/master/bert_vocab_files/bert-base-uncased-vocab.txt
    python scripts/bert_from_detoxify.py toxic_original.ckpt vocab.txt artifacts/pretrained/bert-base-uncased-detoxify

    python -m finsent sentiment --models bert \
        --bert-model artifacts/pretrained/bert-base-uncased-detoxify

Caveat: these are NOT the pristine Google weights. The encoder has seen extra
training on toxic-comment classification, so numbers will differ slightly from
a run that starts from the hub's bert-base-uncased.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification, BertModel


def main(ckpt_path: str, vocab_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # weights_only=True: never unpickle arbitrary objects from a downloaded file.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"]
    classes = ckpt["config"]["dataset"]["args"]["classes"]

    # Lay the tokenizer files out the way the hub does, then load the directory.
    # (Loading from a directory behaves the same in transformers 4.x and 5.x;
    # the tokenizer constructors' keyword names do not.)
    shutil.copyfile(vocab_path, out / "vocab.txt")
    (out / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertTokenizer", "do_lower_case": True, "model_max_length": 512}, indent=2)
    )
    tokenizer = AutoTokenizer.from_pretrained(out)
    config = BertConfig()  # the defaults ARE bert-base-uncased
    n_vocab = state["bert.embeddings.word_embeddings.weight"].shape[0]
    assert len(tokenizer) == config.vocab_size == n_vocab, (len(tokenizer), config.vocab_size, n_vocab)
    assert tokenizer.convert_tokens_to_ids(["the", "hello"]) == [1996, 7592], "not the bert-base-uncased vocabulary"

    # --- sanity check: with the toxicity head attached, the model should still
    # do its original job. If the vocabulary did not line up with the weights
    # the two scores below would be indistinguishable.
    clf = BertForSequenceClassification(BertConfig(num_labels=len(classes)))
    missing, unexpected = clf.load_state_dict(state, strict=False)
    assert not missing, f"missing weights: {missing}"
    clf.eval()
    probes = ["Thank you, that was a really helpful explanation.", "You are a worthless idiot and I hate you."]
    with torch.no_grad():
        scores = torch.sigmoid(clf(**tokenizer(probes, return_tensors="pt", padding=True)).logits)[:, 0]
    print(f"toxicity sanity check: polite={scores[0]:.3f}  insult={scores[1]:.3f}")
    assert scores[0] < 0.1 and scores[1] > 0.9, "weights and vocabulary do not seem to match"

    # --- keep the encoder only ---
    encoder = BertModel(config)
    enc_state = {k[len("bert."):]: v for k, v in state.items() if k.startswith("bert.")}
    missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
    assert not missing, f"missing weights: {missing}"
    encoder.save_pretrained(out)
    print(f"wrote {out}  ({sum(p.numel() for p in encoder.parameters()) / 1e6:.1f}M parameters)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
