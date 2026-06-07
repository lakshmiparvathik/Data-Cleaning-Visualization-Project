import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

# Fill missing values in Age column
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Handle Outliers using IQR Method

Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df = df[(df['Age'] >= lower_bound) & (df['Age'] <= upper_bound)]


# Save cleaned dataset
df.to_csv("cleaned_titanic.csv", index=False)

# Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

# Age Distribution
plt.figure(figsize=(6,4))
df['Age'].hist(bins=20)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

# Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()

print("Cleaned Dataset Shape:", df.shape)
print("Project Completed Successfully!")