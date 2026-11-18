import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("StudentsPerformance.csv")

print("Original Dataset:")
print(df.head())

scores = df[["gender","math score"]]

print("Selected coloumns:")
print(scores.head())

threshold = 50

filtered_students = scores[scores["math score"]>threshold]

print(f"Students with math score more than {threshold}")
print(filtered_students)

plt.figure(figsize=(8,5))
plt.hist(scores["math score"], bins=10, edgecolor="black")
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Number of Students")
plt.grid(axis="y", alpha=0.3)
plt.show()