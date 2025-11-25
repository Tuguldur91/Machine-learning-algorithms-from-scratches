import pandas as pd
import numpy as np

# Load the dataset
file_path = "diabetes[1].csv"
df = pd.read_csv(file_path)
print(df.head())  # Display the first few rows to inspect the dataset

# Assuming the target column is named "target" and features are all other columns
X = df.drop(columns=["target"]).values
y = df["target"].values
print(X)
print(y)