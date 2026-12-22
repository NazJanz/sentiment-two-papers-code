"""STEP 1: split reviews_50k.csv into train (80%) and test (20%) ONCE.
Both models must use these exact files."""
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from common import DATA, TRAIN_CSV, TEST_CSV

SOURCE = DATA / "reviews_50k.csv"

if (TRAIN_CSV.exists() or TEST_CSV.exists()) and "--force" not in sys.argv:
    sys.exit("train.csv / test.csv already exist. Not overwriting (use --force only if you really must).")

df = pd.read_csv(SOURCE)
df = df.dropna(subset=["Text"])
print("Loaded:", df.shape)

# stratify=label keeps the positive/negative ratio the same in train and test
train, test = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=42)
train.to_csv(TRAIN_CSV, index=False)
test.to_csv(TEST_CSV, index=False)

print("Train:", train.shape, train["label"].value_counts().to_dict())
print("Test :", test.shape, test["label"].value_counts().to_dict())
