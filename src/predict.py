"""Prediction functions for BOTH models (also reused later by the Hugging Face Space).
Run this file to test: python src/predict.py"""
import json
import time
import numpy as np
import torch

from common import MODELS, clean_text, encode_text
from models import CNNRNN
import embeddings_b as eb

DEVICE = "cpu"          # same as a free Hugging Face Space (CPU)
_cache = {}             # models are loaded only once


def _load_c():
    if "c" not in _cache:
        d = MODELS / "model_c"
        cfg = json.loads((d / "config.json").read_text())
        vocab = json.loads((d / "vocab.json").read_text())
        net = CNNRNN(np.zeros((cfg["vocab_size"], cfg["embed_dim"]), dtype=np.float32))
        net.load_state_dict(torch.load(d / "model.pt", map_location=DEVICE))
        _cache["c"] = (net.eval(), vocab, cfg["max_len"])
    return _cache["c"]


def _load_b():
    if "b" not in _cache:
        from xgboost import XGBClassifier
        clf = XGBClassifier()
        clf.load_model(str(MODELS / "model_b" / "xgb.json"))
        tokenizer, encoder, _ = eb.load_encoder(DEVICE)
        _cache["b"] = (clf, tokenizer, encoder)
    return _cache["b"]


def _result(prob_pos, t0):
    label = "positive" if prob_pos >= 0.5 else "negative"
    conf = prob_pos if prob_pos >= 0.5 else 1 - prob_pos
    return {"label": label, "confidence": round(float(conf), 4),
            "prob_positive": round(float(prob_pos), 4),
            "time_ms": round((time.perf_counter() - t0) * 1000, 2)}


def predict_model_c(text: str) -> dict:
    net, vocab, max_len = _load_c()
    t0 = time.perf_counter()
    x = torch.tensor([encode_text(text, vocab, max_len)], dtype=torch.long)
    with torch.no_grad():
        prob = torch.sigmoid(net(x)).item()
    return _result(prob, t0)


def predict_model_b(text: str) -> dict:
    clf, tokenizer, encoder = _load_b()
    t0 = time.perf_counter()
    emb = eb.embed_texts([text], tokenizer, encoder, DEVICE, show_progress=False)
    prob = float(clf.predict_proba(emb)[0, 1])
    return _result(prob, t0)


def batch_prob_c(texts, chunk=1024):
    """Fast probabilities for many reviews (used by evaluate.py)."""
    net, vocab, max_len = _load_c()
    ids = torch.tensor([encode_text(t, vocab, max_len) for t in texts], dtype=torch.long)
    probs = []
    with torch.no_grad():
        for i in range(0, len(ids), chunk):
            probs.append(torch.sigmoid(net(ids[i:i + chunk])).numpy())
    return np.concatenate(probs)


def batch_prob_b_from_embeddings(embeddings):
    clf = _load_b()[0]
    return clf.predict_proba(embeddings)[:, 1]


if __name__ == "__main__":
    samples = ["These cookies are delicious, I will definitely buy them again!",
               "Terrible taste and the package arrived broken. Waste of money.",
               "It is okay, nothing special but not bad either."]
    for s in samples:
        print("\nReview:", s)
        print(" Model B (RoBERTa+XGBoost):", predict_model_b(s))
        print(" Model C (CNN-RNN)        :", predict_model_c(s))
