import pandas as pd
import numpy as np

df = pd.read_csv("Coffee_Chain_Sales.csv")

print (df.head())

# 1
print(f"Number of rows: {df.shape[0]}")
print(f"Number of coloumns: {df.shape[1]}")

print(df.columns)

print(df.dtypes)

numerical = df.select_dtypes(include=np.number).columns
print("Numerical columns:")
print(numerical)

categorical = df.select_dtypes(include="object").columns
print("Categorical columns:")
print(categorical)

print("Date/Time columns:")
print(df.select_dtypes(include="datetime").columns)

print("Missing values in each column:")
print(df.isnull().sum())

print(f"Duplicated rows: {df.duplicated().sum()}")

for col in categorical:
    print(col)
    print(df[col].unique())


numerical_cols = df.select_dtypes(include=np.number).columns
print(df[numerical_cols].describe().T)

columns = ["Sales", "Profit", "Cogs"]

for col in columns:
    print("\n", col)
    print("Mean   :", df[col].mean())
    print("Median :", df[col].median())
    print("Mode   :", df[col].mode())

