import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("StudentsPerformance.csv")

scores = ["math score", "reading score", "writing score"]
categorical = ["gender", "race/ethnicity", "parental level of education",
               "lunch", "test preparation course"]

print("1. Dataset Shape:", df.shape)
print("Total Students (Rows):", df.shape[0])
print("Total Features (Columns):", df.shape[1])

print("\n2. Column Names and Data Types:")
print(df.dtypes)

print("\nVariable Classification:")
for col in df.columns:
    if col in scores:
        print(col, ": Numerical")
    else:
        print(col, ": Categorical")

print("\n3. Missing Values:")
print(df.isnull().sum())

for col in scores:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

for col in categorical:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Handling:")
print(df.isnull().sum())

print("\n4. Duplicate Rows:", df.duplicated().sum())

print("\nUnique Categorical Entries:")
for col in categorical:
    print(col, ":", df[col].unique())

for col in categorical:
    df[col] = df[col].astype(str).str.strip()

print("\n5. Summary Statistics:")
print(df[scores].describe())

print("\n6. Mean:")
print(df[scores].mean())

print("\nMedian:")
print(df[scores].median())

print("\nMode:")
print(df[scores].mode().iloc[0])

print("\n7. Detailed Statistics:")
for col in scores:
    minimum = df[col].min()
    maximum = df[col].max()
    data_range = maximum - minimum
    variance = df[col].var()
    std_dev = df[col].std()
    q1 = df[col].quantile(0.25)
    q2 = df[col].quantile(0.50)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    mean = df[col].mean()
    cv = (std_dev / mean) * 100

    print("\n", col)
    print("Minimum:", minimum)
    print("Maximum:", maximum)
    print("Range:", data_range)
    print("Variance:", variance)
    print("Standard Deviation:", std_dev)
    print("Q1:", q1)
    print("Q2 (Median):", q2)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Coefficient of Variation (%):", cv)

print("\n8. Skewness:")
for col in scores:
    skewness = df[col].skew()
    print(col, "Skewness:", skewness)

    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], bins=15, kde=True)
    plt.title("Histogram of " + col.title())
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="gender")
plt.title("Students by Gender")
plt.xlabel("Gender")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.countplot(data=df, y="parental level of education",
              order=df["parental level of education"].value_counts().index)
plt.title("Students by Parents' Education")
plt.xlabel("Frequency")
plt.ylabel("Parents' Education")
plt.tight_layout()
plt.show()

gender_counts = df["gender"].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(gender_counts, labels=gender_counts.index, autopct="%1.1f%%",
        startangle=90)
plt.title("Proportion of Students by Gender")
plt.show()

counts = df["parental level of education"].value_counts()
cumulative_percentage = counts.cumsum() / counts.sum() * 100

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(counts.index, counts.values)
ax1.set_xlabel("Parents' Education")
ax1.set_ylabel("Frequency")
ax1.tick_params(axis="x", rotation=35)

ax2 = ax1.twinx()
ax2.plot(counts.index, cumulative_percentage.values, marker="o")
ax2.set_ylabel("Cumulative Percentage")
ax2.set_ylim(0, 110)

plt.title("Pareto Chart of Parents' Education")
plt.tight_layout()
plt.show()

print("\n12. Stem-and-Leaf Plot for Math Score:")
math_scores = sorted(df["math score"].dropna().astype(int))

for stem in range(min(math_scores) // 10, max(math_scores) // 10 + 1):
    leaves = [str(score % 10) for score in math_scores if score // 10 == stem]
    print(stem, "|", " ".join(leaves))

print("Key: 7 | 5 means 75")

plt.figure(figsize=(8, 5))
sns.boxplot(data=df[scores])
plt.title("Box Plot of Math, Reading and Writing Scores")
plt.ylabel("Score")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="math score", y="reading score")
plt.title("Math Score vs Reading Score")
plt.xlabel("Math Score")
plt.ylabel("Reading Score")
plt.tight_layout()
plt.show()

print("\nCorrelation between Math and Reading:",
      df["math score"].corr(df["reading score"]))

print("\n15. Score Statistics by Gender:")
print(df.groupby("gender")[scores].agg(["mean", "median", "std"]))

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="gender", y="math score")
plt.title("Math Scores by Gender")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="gender", y="reading score")
plt.title("Reading Scores by Gender")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="gender", y="writing score")
plt.title("Writing Scores by Gender")
plt.tight_layout()
plt.show()

parent_means = df.groupby("parental level of education")[scores].mean()

print("\n16. Average Scores by Parents' Education:")
print(parent_means)

parent_means.plot(kind="bar", figsize=(11, 5))
plt.title("Average Scores by Parents' Education")
plt.xlabel("Parents' Education")
plt.ylabel("Average Score")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))
sns.boxplot(data=df, x="parental level of education", y="writing score")
plt.title("Writing Scores by Parents' Education")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

print("\n17. Test Preparation Course Comparison:")
print(df.groupby("test preparation course")[scores].agg(["mean", "median", "std"]))

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="test preparation course", y="math score")
plt.title("Math Scores by Test Preparation Course")
plt.xlabel("Test Preparation Course")
plt.ylabel("Math Score")
plt.tight_layout()
plt.show()

print("\n18. Outlier Detection using IQR:")
for col in scores:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

    print("\n", col)
    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Number of Outliers:", len(outliers))
    print("Outlier Values:", outliers.tolist())

