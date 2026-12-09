
import math
from collections import Counter
import pandas as pd

# Sample dataset
data = pd.DataFrame({
    "StudyHours": ["Low", "Low", "Medium", "Medium",
                   "High", "High", "High", "Low"],
    "Attendance": ["Low", "High", "Low", "High",
                   "Low", "High", "High", "Low"],
    "Result": ["Fail", "Fail", "Fail", "Pass",
               "Pass", "Pass", "Pass", "Fail"]
})

def entropy(labels):
    counts = Counter(labels)
    total = len(labels)
    result = 0

    for count in counts.values():
        p = count / total
        result -= p * math.log2(p)

    return result

def information_gain(df, feature, target):
    parent_entropy = entropy(df[target])
    weighted_entropy = 0

    for value, subset in df.groupby(feature):
        weight = len(subset) / len(df)
        weighted_entropy += weight * entropy(subset[target])

    return parent_entropy - weighted_entropy

def build_tree(df, features, target):
    labels = df[target]

    # If all examples have the same class
    if labels.nunique() == 1:
        return labels.iloc[0]

    # If no features remain, return majority class
    if not features:
        return labels.mode()[0]

    # Find feature with highest information gain
    best_feature = max(
        features,
        key=lambda f: information_gain(df, f, target)
    )

    tree = {best_feature: {}}
    remaining = [f for f in features if f != best_feature]

    for value, subset in df.groupby(best_feature):
        tree[best_feature][value] = build_tree(
            subset, remaining, target
        )

    return tree

features = ["StudyHours", "Attendance"]
tree = build_tree(data, features, "Result")

print("Dataset entropy:", round(entropy(data["Result"]), 3))

for feature in features:
    print(feature, "Information Gain:",
          round(information_gain(data, feature, "Result"), 3))

print("Decision Tree:", tree)
