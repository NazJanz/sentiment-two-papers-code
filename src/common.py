"""Shared helpers: folder paths and the text-cleaning function used by Model C."""
import re
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Project folders (ROOT = the folder that contains "src")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# Same split files for BOTH models (created once by split_data.py)
TRAIN_CSV = DATA / "train.csv"
TEST_CSV = DATA / "test.csv"

# Stop-word list, but we KEEP negation words: "not good" must stay negative.
NEGATIONS = {"not", "no", "nor", "never", "nothing", "cannot", "none",
             "neither", "nobody", "nowhere"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS


def clean_text(text: str) -> str:
    """Paper C style preprocessing: lowercase, drop html/numbers/punctuation,
    remove stop-words, collapse extra spaces."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)       # remove html tags like <br />
    text = re.sub(r"[^a-z\s]", " ", text)      # keep letters only (no digits/punctuation)
    words = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)


def encode_text(text: str, word2idx: dict, max_len: int):
    """Turn a review into a list of word ids of fixed length (max_len).
    id 0 = padding. We pad on the LEFT so the RNN's last step sees real words."""
    tokens = clean_text(text).split()
    ids = [word2idx[w] for w in tokens if w in word2idx][:max_len]
    return [0] * (max_len - len(ids)) + ids
