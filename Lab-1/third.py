import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("AlcoholConsumption.csv")

print(df.head())

relevant_columns = df[["sex", "age", "Dalc", "Walc"]]

print(relevant_columns.head())

high_alcohol = relevant_columns[(relevant_columns["Dalc"]>=4) & (relevant_columns["Walc"]>=4)]

print(high_alcohol.head())

avg_dalc = df.groupby("sex")["Dalc"].mean()

plt.figure(figsize=(6,5))
plt.bar(avg_dalc.index, avg_dalc.values, edgecolor="black")

plt.title("Average Workday Alcohol Consumption by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Workday Alcohol Consumption")
plt.grid(axis="y", alpha=0.3)

plt.show()

high_alcohol.to_csv("AtRiskStudents.csv", index=False)