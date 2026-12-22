"""STEP 3: Model B = Paper B style (Mollah et al., IEEE 2024)
RoBERTa embeddings + XGBoost classifier with class-imbalance handling."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from common import TRAIN_CSV, TEST_CSV, DATA, MODELS
import embeddings_b as eb

SEED = 42
EMB_TRAIN, EMB_TEST = DATA / "emb_train.npy", DATA / "emb_test.npy"

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)

# 1) RoBERTa embeddings (slow part). Computed ONCE and cached in .npy files.
tokenizer = encoder = device = None

def get_embeddings(path, texts):
    """Load cached embeddings if the file exists, else compute and save them."""
    global tokenizer, encoder, device
    if path.exists():
        print("Using cached", path.name)
        return np.load(path)
    if encoder is None:
        tokenizer, encoder, device = eb.load_encoder()
        print("Device:", device)
    emb = eb.embed_texts(texts, tokenizer, encoder, device)
    np.save(path, emb)               # saved right away
    return emb

X_train = get_embeddings(EMB_TRAIN, train["Text"])
X_test = get_embeddings(EMB_TEST, test["Text"])
y_train, y_test = train["label"].values, test["label"].values

# 2) Class imbalance: ~85% positive. scale_pos_weight = (#negative / #positive)
#    makes mistakes on the rare class count more (Paper B also handles imbalance).
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
spw = float(neg / pos)
print(f"negative={neg}, positive={pos}, scale_pos_weight={spw:.3f}")

# 3) Hold out 10% of training data for early stopping
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.10,
                                            stratify=y_train, random_state=SEED)
clf = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                    scale_pos_weight=spw, eval_metric="logloss",
                    early_stopping_rounds=20, random_state=SEED, n_jobs=-1)
t0 = time.time()
clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=50)
train_seconds = time.time() - t0

print("TEST accuracy (quick check):", round(float((clf.predict(X_test) == y_test).mean()), 4))

# 4) Save the classifier and the exact embedding settings (needed for prediction later)
out = MODELS / "model_b"
out.mkdir(parents=True, exist_ok=True)
clf.save_model(str(out / "xgb.json"))
(out / "config.json").write_text(json.dumps({
    "encoder": eb.MODEL_NAME, "pooling": eb.POOLING, "max_length": eb.MAX_LENGTH,
    "scale_pos_weight": spw, "best_iteration": int(clf.best_iteration),
    "xgb_train_seconds": round(train_seconds, 1)}, indent=2))
print("Saved to", out)
