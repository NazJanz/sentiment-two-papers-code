"""RoBERTa sentence embeddings (used by Model B, both in training and in predict)."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "roberta-base"
MAX_LENGTH = 128
POOLING = "mean"      # average of all token vectors (padding ignored)


def load_encoder(device=None):
    """Download (first time only) and load RoBERTa. device=None -> GPU if available, else CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    return tokenizer, encoder, device


def embed_texts(texts, tokenizer, encoder, device, batch_size=32, show_progress=True):
    """Return an array (len(texts), 768): one vector per review."""
    texts = list(texts)
    # sort by length so batches have little padding (much faster), restore order at the end
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), encoder.config.hidden_size), dtype=np.float32)
    starts = range(0, len(texts), batch_size)
    if show_progress:
        from tqdm import tqdm
        starts = tqdm(starts, desc="RoBERTa embeddings")
    with torch.no_grad():
        for s in starts:
            idx = order[s:s + batch_size]
            batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt").to(device)
            hidden = encoder(**batch).last_hidden_state            # (b, tokens, 768)
            mask = batch["attention_mask"].unsqueeze(-1)            # 1 = real token, 0 = padding
            mean = (hidden * mask).sum(1) / mask.sum(1)             # mean pooling
            out[idx] = mean.cpu().numpy()
    return out
