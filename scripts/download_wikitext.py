from datasets import load_dataset
import os

ds = load_dataset("wikitext", "wikitext-2-raw-v1")
os.makedirs("data/raw/train", exist_ok=True)
os.makedirs("data/raw/dev", exist_ok=True)
os.makedirs("data/raw/test", exist_ok=True)

ds["train"].to_csv("data/raw/train/train.csv", index=False)
ds["validation"].to_csv("data/raw/dev/dev.csv", index=False)
ds["test"].to_csv("data/raw/test/test.csv", index=False)

print("Saved WikiText2 splits to data/raw/*", flush=True)

