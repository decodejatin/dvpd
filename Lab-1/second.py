import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Mall_Customers.csv")

print(df.head())

relevent_coloumns = df[["Annual Income (k$)","Spending Score (1-100)"]]

print(relevent_coloumns)

threshold = 50

filtered_customers = relevent_coloumns[relevent_coloumns["Spending Score (1-100)"]>threshold]

print(filtered_customers)

plt.figure(figsize=(8,5))
plt.scatter(relevent_coloumns["Annual Income (k$)"],relevent_coloumns["Spending Score (1-100)"])
plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.grid(True, alpha=0.3)
plt.show()

filtered_customers.to_csv("HigherSpenderList.csv", index=False)