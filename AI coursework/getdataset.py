from datasets import load_dataset
import os

# Create output directory
os.makedirs("data/imdb", exist_ok=True)

# Download dataset from Hugging Face (cached locally)
dataset = load_dataset("stanfordnlp/imdb")

# Save train and test splits as CSV
dataset["train"].to_csv("data/imdb/train.csv", index=False)
dataset["test"].to_csv("data/imdb/test.csv", index=False)

print("Saved:")
print(" - data/imdb/train.csv")
print(" - data/imdb/test.csv")
