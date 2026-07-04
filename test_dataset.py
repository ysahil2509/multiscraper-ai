from dataset import get_dataset
from config import TRAIN_FILE

print("=" * 50)
print("Loading Dataset...")
print("=" * 50)

dataset = get_dataset(TRAIN_FILE)

print("\nDataset Loaded Successfully!\n")

print(dataset)

print("\nNumber of Samples:")

print(len(dataset))

print("\nFirst Sample:\n")

print(dataset[0])

print("\nAvailable Columns:")

print(dataset.column_names)