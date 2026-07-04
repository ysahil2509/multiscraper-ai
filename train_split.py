import pandas as pd

train = pd.read_csv("dataset/train_clean.csv")
valid = pd.read_csv("dataset/validation_clean.csv")
test = pd.read_csv("dataset/test_clean.csv")

print("Training :", train.shape)
print("Validation :", valid.shape)
print("Testing :", test.shape)

print(train.head())