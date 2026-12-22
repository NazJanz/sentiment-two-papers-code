"""Uploads both models and the Space to the Hugging Face Hub.
Login first (token is typed into the terminal, NEVER written in code):   hf auth login
Run:  python upload_to_hub.py --username YOUR_HF_USERNAME"""
import argparse
import json
import shutil
from pathlib import Path
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--username", required=True)
ap.add_argument("--space-only", action="store_true", help="skip the model uploads (already done)")
args = ap.parse_args()

ROOT = Path(__file__).parent
api = HfApi()        # uses the login saved by `hf auth login`
user = args.username

CARD_B = """---
license: mit
tags: [sentiment-analysis, xgboost, roberta]
---
# Model B: RoBERTa embeddings + XGBoost
Reproduction of Mollah et al., "Adapting Contextual Embedding to Identify Sentiment of
E-commerce Consumer Reviews with Addressing Class Imbalance Issues," IEEE, 2024.
Trained on a 50,000-review stratified sample of Amazon Fine Food Reviews (binary sentiment).
`xgb.json` is the classifier; reviews are first embedded with `roberta-base` (mean pooling, max_length 128).
"""
CARD_C = """---
license: mit
tags: [sentiment-analysis, pytorch, cnn, rnn]
---
# Model C: Word2Vec + hybrid CNN-RNN
Reproduction (without BCA feature selection) of M. H. Abdalla et al., "Sentiment Analysis Based on
Hybrid Neural Network Techniques Using Binary Coordinate Ascent Algorithm," IEEE Access, vol. 11, 2023.
Trained on a 50,000-review stratified sample of Amazon Fine Food Reviews (binary sentiment).
"""

repos = {}
for key, name, folder, card in [("model_b", "sentiment-model-b-roberta-xgboost", "models/model_b", CARD_B),
                                ("model_c", "sentiment-model-c-cnn-rnn", "models/model_c", CARD_C)]:
    repo_id = f"{user}/{name}"
    repos[key] = repo_id
    if args.space_only:
        continue
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(ROOT / folder), repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="model")
    print("Uploaded model:", f"https://huggingface.co/{repo_id}")

# Tell the Space which model repos to load, and ship our evaluation numbers with it
space_dir = ROOT / "space"
(space_dir / "space_config.json").write_text(json.dumps(repos, indent=2))
metrics = ROOT / "results" / "metrics.json"
if metrics.exists():
    shutil.copy(metrics, space_dir / "metrics.json")
else:
    print("WARNING: results/metrics.json not found (run evaluate.py first).")

space_id = f"{user}/sentiment-compare"
# zero-a10g = ZeroGPU: the only way a FREE account can host a Gradio Space
api.create_repo(space_id, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
api.upload_folder(folder_path=str(space_dir), repo_id=space_id, repo_type="space",
                  ignore_patterns=["__pycache__/*", "*.pyc"])
print("Uploaded Space:", f"https://huggingface.co/spaces/{space_id}")
print("Space URL (for the frontend API_BASE):", f"https://{user.lower()}-sentiment-compare.hf.space")
