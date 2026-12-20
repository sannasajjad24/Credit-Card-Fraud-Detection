
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/creditcard_cleaned.csv")

# Count normal and fraud transactions
class_counts = df["Class"].value_counts()

print("Transaction Distribution:")
print(class_counts)

# Create bar chart
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Class")

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Normal", "Fraud"])

plt.savefig("transaction_distribution.png")
plt.show()


# Analyze transaction amounts
print("\nTransaction Amount Analysis:")

print(df.groupby("Class")["Amount"].describe())

# Boxplot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    showfliers=False
)

plt.title("Transaction Amount: Normal vs Fraud")
plt.xlabel("Transaction Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.xticks([0, 1], ["Normal", "Fraud"])

plt.savefig("transaction_amount_analysis.png")
plt.show()


# Analyze correlation with fraud class

correlation = df.corr(numeric_only=True)["Class"].drop("Class")

correlation = correlation.sort_values()

print("\nFeature Correlation with Fraud Class:")
print(correlation)

# Plot correlation
plt.figure(figsize=(10, 8))

correlation.plot(kind="barh")

plt.title("Feature Correlation with Fraud Class")
plt.xlabel("Correlation Value")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig("feature_correlation.png")
plt.show()
