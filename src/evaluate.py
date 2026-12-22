"""STEP 4: evaluate BOTH models on the SAME test set and compare with the papers' claims."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

from common import TEST_CSV, DATA, MODELS, RESULTS
import predict as P

RESULTS.mkdir(exist_ok=True)
test = pd.read_csv(TEST_CSV)
y = test["label"].values

# ---------- 1) Predictions on the full test set ----------
prob_c = P.batch_prob_c(test["Text"])
prob_b = P.batch_prob_b_from_embeddings(np.load(DATA / "emb_test.npy"))   # cached by train_model_b.py


def metrics(prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),          # positive class
        "recall": recall_score(y, pred),                # positive class
        "f1": f1_score(y, pred),                        # positive class
        "macro_f1": f1_score(y, pred, average="macro"),  # average of both classes (fair for imbalance)
        "negative_f1": f1_score(y, pred, pos_label=0),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),  # [[TN, FP], [FN, TP]]
    }


res = {"model_b": metrics(prob_b), "model_c": metrics(prob_c)}

# ---------- 2) Inference time: 500 random reviews, one review at a time ----------
sample = test["Text"].sample(500, random_state=42).tolist()
for name, fn in [("model_b", P.predict_model_b), ("model_c", P.predict_model_c)]:
    for t in sample[:5]:
        fn(t)                                            # warm-up (not counted)
    times = [fn(t)["time_ms"] for t in sample]
    res[name]["ms_per_review_mean"] = float(np.mean(times))
    res[name]["ms_per_review_median"] = float(np.median(times))

# ---------- 3) Model size on disk (MB) ----------
def folder_mb(d):
    return sum(f.stat().st_size for f in d.glob("*") if f.is_file()) / 1e6

enc_params = sum(p.numel() for p in P._load_b()[2].parameters())
res["model_c"]["size_mb"] = folder_mb(MODELS / "model_c")
res["model_b"]["size_mb_classifier_only"] = folder_mb(MODELS / "model_b")
res["model_b"]["size_mb"] = folder_mb(MODELS / "model_b") + enc_params * 4 / 1e6   # + RoBERTa (float32)

# ---------- 4) Paper claims (full 568k dataset) vs our 50k sample ----------
res["paper_claims"] = {
    "model_b_accuracy": 0.9329,              # Mollah et al. 2024, binary
    "model_c_accuracy_no_feature_selection": 0.7428,   # Abdalla et al. 2023, hybrid CNN-RNN
    "model_c_accuracy_with_BCA": 0.9791,
    "note": "Papers used the full 568k reviews; we use a 50,000-review stratified sample (seed 42)."}
res["difference_vs_paper"] = {
    "model_b": res["model_b"]["accuracy"] - 0.9329,
    "model_c_vs_no_BCA": res["model_c"]["accuracy"] - 0.7428,
    "model_c_vs_BCA": res["model_c"]["accuracy"] - 0.9791}
res["test_size"] = int(len(test))

(RESULTS / "metrics.json").write_text(json.dumps(res, indent=2))

# ---------- 5) Comparison table ----------
rows = [
    ["Accuracy", res["model_b"]["accuracy"], res["model_c"]["accuracy"]],
    ["Precision (positive)", res["model_b"]["precision"], res["model_c"]["precision"]],
    ["Recall (positive)", res["model_b"]["recall"], res["model_c"]["recall"]],
    ["F1 (positive)", res["model_b"]["f1"], res["model_c"]["f1"]],
    ["Macro-F1", res["model_b"]["macro_f1"], res["model_c"]["macro_f1"]],
    ["F1 (negative)", res["model_b"]["negative_f1"], res["model_c"]["negative_f1"]],
    ["Inference ms/review (mean, CPU)", res["model_b"]["ms_per_review_mean"], res["model_c"]["ms_per_review_mean"]],
    ["Model size (MB)", res["model_b"]["size_mb"], res["model_c"]["size_mb"]],
    ["Paper-claimed accuracy", 0.9329, "0.7428 (no BCA) / 0.9791 (BCA)"],
    ["Our accuracy - paper (no BCA for C)", res["difference_vs_paper"]["model_b"], res["difference_vs_paper"]["model_c_vs_no_BCA"]],
]
table = pd.DataFrame(rows, columns=["Metric", "Model B (RoBERTa+XGBoost)", "Model C (Word2Vec+CNN-RNN)"])
table.to_csv(RESULTS / "comparison.csv", index=False)
print(table.to_string(index=False))
print("\nNote: papers used the full 568k reviews; we used a 50k stratified sample.")
