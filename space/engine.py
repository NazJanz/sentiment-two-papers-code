"""Loads both models from the Hugging Face Hub and predicts with them.
Self-contained on purpose: the Space does not need the rest of the project."""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier

MAX_CHARS = 3000   # longer reviews are cut (keeps the API fast)

# Repo ids are written into space_config.json by upload_to_hub.py (no editing needed).
_cfg_file = Path(__file__).parent / "space_config.json"
_cfg = json.loads(_cfg_file.read_text()) if _cfg_file.exists() else {}
REPO_B = os.environ.get("MODEL_B_REPO", _cfg.get("model_b", ""))
REPO_C = os.environ.get("MODEL_C_REPO", _cfg.get("model_c", ""))

# ---- same text cleaning as training (src/common.py) ----
NEGATIONS = {"not", "no", "nor", "never", "nothing", "cannot", "none",
             "neither", "nobody", "nowhere"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


def encode_text(text, word2idx, max_len):
    ids = [word2idx[w] for w in clean_text(text).split() if w in word2idx][:max_len]
    return [0] * (max_len - len(ids)) + ids


# ---- same network as training (src/models.py) ----
class CNNRNN(nn.Module):
    def __init__(self, embedding_matrix, conv_filters=64, rnn_units=64, dropout=0.5):
        super().__init__()
        weights = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=True, padding_idx=0)
        self.conv = nn.Conv1d(weights.shape[1], conv_filters, kernel_size=1)
        self.pool = nn.MaxPool1d(2)
        self.rnn = nn.RNN(conv_filters, rnn_units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(rnn_units, 1)

    def forward(self, x):
        e = self.embedding(x)
        c = torch.relu(self.conv(e.transpose(1, 2)))
        p = self.pool(c).transpose(1, 2)
        _, h = self.rnn(p)
        h = self.dropout(h.squeeze(0))
        return self.out(h).squeeze(1)


def _result(prob_pos, t0):
    label = "positive" if prob_pos >= 0.5 else "negative"
    conf = prob_pos if prob_pos >= 0.5 else 1 - prob_pos
    return {"label": label, "confidence": round(float(conf), 4),
            "prob_positive": round(float(prob_pos), 4),
            "time_ms": round((time.perf_counter() - t0) * 1000, 1)}


class Engine:
    def __init__(self):
        if not REPO_B or not REPO_C:
            raise RuntimeError("Model repo ids are missing. Run upload_to_hub.py first "
                               "(it writes space_config.json).")
        torch.set_num_threads(max(1, (os.cpu_count() or 2)))
        # Model C: CNN-RNN
        self.cfg_c = json.loads(Path(hf_hub_download(REPO_C, "config.json")).read_text())
        self.vocab = json.loads(Path(hf_hub_download(REPO_C, "vocab.json")).read_text())
        self.net = CNNRNN(np.zeros((self.cfg_c["vocab_size"], self.cfg_c["embed_dim"]),
                                   dtype=np.float32))
        self.net.load_state_dict(torch.load(hf_hub_download(REPO_C, "model.pt"),
                                            map_location="cpu"))
        self.net.eval()
        # Model B: RoBERTa encoder + XGBoost
        self.cfg_b = json.loads(Path(hf_hub_download(REPO_B, "config.json")).read_text())
        self.clf = XGBClassifier()
        self.clf.load_model(hf_hub_download(REPO_B, "xgb.json"))
        self.tok = AutoTokenizer.from_pretrained(self.cfg_b["encoder"])
        self.enc = AutoModel.from_pretrained(self.cfg_b["encoder"]).eval()
        self.predict_both("warm up")      # first call is slow, so do it at startup

    def predict_c(self, text):
        t0 = time.perf_counter()
        x = torch.tensor([encode_text(text, self.vocab, self.cfg_c["max_len"])])
        with torch.no_grad():
            prob = torch.sigmoid(self.net(x)).item()
        return _result(prob, t0)

    def predict_b(self, text):
        t0 = time.perf_counter()
        batch = self.tok([text], padding=True, truncation=True,
                         max_length=self.cfg_b["max_length"], return_tensors="pt")
        with torch.no_grad():
            hidden = self.enc(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        emb = ((hidden * mask).sum(1) / mask.sum(1)).numpy()      # mean pooling
        return _result(float(self.clf.predict_proba(emb)[0, 1]), t0)

    def predict_both(self, text):
        text = (text or "").strip()
        if not text:
            raise ValueError("Please enter a review.")
        text = text[:MAX_CHARS]
        b, c = self.predict_b(text), self.predict_c(text)
        return {"input": text, "model_b": b, "model_c": c,
                "agree": b["label"] == c["label"]}
