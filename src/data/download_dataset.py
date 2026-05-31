from datasets import load_dataset

print("Downloading dataset....")

dataset = load_dataset(
    "nvidia/Nemotron-Instruction-Following-Chat-v1"
)

print(dataset)

dataset.save_to_disk("data/raw/nemotron")

print("Dataset saved successfully")