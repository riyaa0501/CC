import pandas as pd

df = pd.read_csv("data/bank-full.csv", sep=';')

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nTarget Distribution:")
print(df["y"].value_counts())