import pandas as pd
from sklearn.model_selection import train_test_split

# Sirf zaroori columns padho
df = pd.read_csv("data/Amazon Fine Food Reviews.csv", usecols=["Score", "Summary", "Text"])
df = df.dropna(subset=["Text"])

# Labeling rule: Score 1-2 = negative (0), Score 3-5 = positive (1)
df["label"] = (df["Score"] >= 3).astype(int)
print("Full dataset:", df.shape)
print(df["label"].value_counts())

# 50,000 ka stratified sample (class ratio wahi rahegi)
sample, _ = train_test_split(
    df, train_size=50000, stratify=df["label"], random_state=42
)

sample.to_csv("data/reviews_50k.csv", index=False)
print("Sample:", sample.shape)
print(sample["label"].value_counts())