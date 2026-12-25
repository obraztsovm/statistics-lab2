import pandas as pd

df = pd.read_csv("data/penguins.csv")

print(df.head())
print(df.shape)
print(df.isna().sum())