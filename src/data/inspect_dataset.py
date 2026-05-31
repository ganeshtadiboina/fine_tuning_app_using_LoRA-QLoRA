from datasets import load_from_disk

dataset = load_from_disk("data/raw/nemotron")

print(dataset)

print("\nFIRST SAMPLE:\n")

print(dataset["chat_if"][0])