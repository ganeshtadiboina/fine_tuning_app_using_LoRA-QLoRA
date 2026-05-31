from datasets import load_from_disk

dataset = load_from_disk(
    "data/train_dataset"
)

print(dataset[0]["text"])