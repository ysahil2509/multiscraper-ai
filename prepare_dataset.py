import pandas as pd

# Read original dataset
train = pd.read_csv("dataset/train.csv")
valid = pd.read_csv("dataset/validation.csv")
test = pd.read_csv("dataset/test.csv")

# Keep only required columns
train = train[["article", "highlights"]]
valid = valid[["article", "highlights"]]
test = test[["article", "highlights"]]

# Rename columns
train.columns = ["input_text", "expected_output"]
valid.columns = ["input_text", "expected_output"]
test.columns = ["input_text", "expected_output"]

# Remove missing values
train.dropna(inplace=True)
valid.dropna(inplace=True)
test.dropna(inplace=True)

# Save cleaned files
train.to_csv("dataset/train_clean.csv", index=False)
valid.to_csv("dataset/validation_clean.csv", index=False)
test.to_csv("dataset/test_clean.csv", index=False)

print("Dataset Prepared Successfully!")
print(train.head())
print()
print("Training:", len(train))
print("Validation:", len(valid))
print("Testing:", len(test))