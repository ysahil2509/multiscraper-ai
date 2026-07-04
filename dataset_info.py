import pandas as pd

train = pd.read_csv("dataset/train_clean.csv")

train["input_length"] = train["input_text"].str.split().str.len()
train["summary_length"] = train["expected_output"].str.split().str.len()

print("Average Article Length :", train["input_length"].mean())
print("Average Summary Length :", train["summary_length"].mean())

print("Maximum Article Length :", train["input_length"].max())
print("Minimum Article Length :", train["input_length"].min())
