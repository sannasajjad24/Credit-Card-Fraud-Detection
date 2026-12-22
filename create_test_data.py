import pandas as pd

df = pd.read_csv("dataset/creditcard_cleaned.csv")

normal = df[df["Class"] == 0].sample(5, random_state=42)
fraud = df[df["Class"] == 1].sample(5, random_state=42)

test_data = pd.concat([normal, fraud])
test_data = test_data.sample(frac=1, random_state=42)

test_data.drop(columns=["Class"]).to_csv(
    "dataset/Test Transactions.csv",
    index=False
)

print("Test dataset created successfully!")
print("Normal transactions: 5")
print("Fraud transactions: 5")