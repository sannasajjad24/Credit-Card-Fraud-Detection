
import pandas as pd

def load_dataset(file_path):
    """Load the credit card fraud dataset."""
    df = pd.read_csv(file_path)
    return df


def inspect_dataset(df):
    """Display basic information about the dataset."""
    print("Dataset Shape:", df.shape)

    print("\nMissing Values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nClass Distribution:")
    print(df["Class"].value_counts())

def remove_duplicates(df):
    """Remove duplicate rows from the dataset."""

    before = len(df)

    df = df.drop_duplicates()

    after = len(df)

    print("\nDuplicate Removal Report:")
    print("Rows Before:", before)
    print("Rows After:", after)
    print("Duplicates Removed:", before - after)

    return df    


if __name__ == "__main__":
    data = load_dataset("dataset/creditcard.csv")
    inspect_dataset(data)

if __name__ == "__main__":
    data = load_dataset("dataset/creditcard.csv")
    inspect_dataset(data)

    data = remove_duplicates(data)
    print("\nShape After Duplicate Removal:", data.shape)    

    data.to_csv("dataset/creditcard_cleaned.csv", index=False)
    print("\nCleaned dataset saved successfully!")
