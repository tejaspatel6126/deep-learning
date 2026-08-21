import pandas as pd

# Load dataset
data = pd.read_csv("Titanic-Dataset.csv")

# Display dataset
print(data.head())

# Dataset information
data.info()

# Statistical summary
print(data.describe())

# Check missing values
print(data.isnull().sum())

# Fill missing values
data["Age"] = data["Age"].fillna(data["Age"].mean())
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Remove duplicate rows
data.drop_duplicates(inplace=True)

# Drop Cabin column
data.drop("Cabin", axis=1, inplace=True)

# Check missing values after cleaning
print(data.isnull().sum())

# Save cleaned dataset
data.to_csv("newtitanic.csv", index=False)