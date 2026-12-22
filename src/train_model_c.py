"""STEP 2 (Part 1): Model C = Paper C style (Abdalla et al., IEEE Access 2023)
Word2Vec (400-d) + hybrid CNN-RNN, WITHOUT feature selection (BCA comes later)."""
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from common import TRAIN_CSV, TEST_CSV, MODELS, clean_text, encode_text
from models import CNNRNN

# ---- settings from the paper (Adam, lr 0.001, batch 128, up to 15 epochs, dropout 0.5) ----
EMBED_DIM = 400       # Word2Vec vector size
MAX_LEN = 100         # words kept per review (our choice, reviews average ~80 words)
BATCH_SIZE = 128
MAX_EPOCHS = 15
LR = 0.001
PATIENCE = 3          # stop early if validation loss does not improve for 3 epochs
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# 1) Load the shared train/test files and clean the text
train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)
print("Cleaning text ...")
train["clean"] = train["Text"].apply(clean_text)
test["clean"] = test["Text"].apply(clean_text)

# 2) Train Word2Vec ONLY on the training reviews (no test data leaks in)
print("Training Word2Vec ...")
sentences = [t.split() for t in train["clean"]]
w2v = Word2Vec(sentences, vector_size=EMBED_DIM, window=5, min_count=2,
               workers=4, epochs=5, seed=SEED)
word2idx = {w: i + 1 for i, w in enumerate(w2v.wv.index_to_key)}   # 0 is padding
emb_matrix = np.zeros((len(word2idx) + 1, EMBED_DIM), dtype=np.float32)
emb_matrix[1:] = w2v.wv.vectors
print("Vocabulary size:", len(word2idx))

# 3) Convert reviews to fixed-length id sequences
def to_tensor(df):
    ids = [encode_text(t, word2idx, MAX_LEN) for t in df["Text"]]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(df["label"].values, dtype=torch.float32)

# keep 10% of the training data as validation (for early stopping only)
tr_df, val_df = train_test_split(train, test_size=0.10, stratify=train["label"], random_state=SEED)
X_tr, y_tr = to_tensor(tr_df)
X_val, y_val = to_tensor(val_df)
X_te, y_te = to_tensor(test)
train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)

# 4) Build the model, loss and optimizer
model = CNNRNN(emb_matrix).to(device)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

def evaluate(X, y):
    """Return (loss, accuracy) on a dataset."""
    model.eval()
    losses, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            xb, yb = X[i:i + 1024].to(device), y[i:i + 1024].to(device)
            logits = model(xb)
            losses += loss_fn(logits, yb).item() * len(xb)
            correct += ((logits > 0).float() == yb).sum().item()
    return losses / len(X), correct / len(X)

# 5) Training loop with early stopping
best_loss, best_state, bad_epochs, history = float("inf"), None, 0, []
start = time.time()
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
    val_loss, val_acc = evaluate(X_val, y_val)
    history.append({"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc})
    print(f"Epoch {epoch:2d} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")
    if val_loss < best_loss:
        best_loss, bad_epochs = val_loss, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("Early stopping.")
            break
train_seconds = time.time() - start

# 6) Load the best weights, check on the test set, and save everything needed for prediction
model.load_state_dict(best_state)
test_loss, test_acc = evaluate(X_te, y_te)
print(f"TEST accuracy (quick check): {test_acc:.4f}")

out = MODELS / "model_c"
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "model.pt")
(out / "vocab.json").write_text(json.dumps(word2idx))
(out / "config.json").write_text(json.dumps({
    "embed_dim": EMBED_DIM, "max_len": MAX_LEN, "conv_filters": 64, "rnn_units": 64,
    "dropout": 0.5, "vocab_size": len(word2idx) + 1,
    "epochs_run": len(history), "train_seconds": round(train_seconds, 1),
    "history": history}, indent=2))
print("Saved to", out)
