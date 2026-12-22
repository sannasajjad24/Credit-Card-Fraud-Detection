
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "creditcard_cleaned.csv"

# Dark theme colors
BG_COLOR = "#0B1220"
AXES_COLOR = "#111C2E"
TEXT_COLOR = "#E2E8F0"
BLUE = "#38BDF8"
PURPLE = "#A78BFA"
PINK = "#F472B6"

# Global styling
sns.set_theme(style="darkgrid")

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": AXES_COLOR,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "grid.color": "#334155",
    "grid.alpha": 0.35,
    "font.size": 11
})

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)


# ==================================================
# 1. TRANSACTION DISTRIBUTION
# ==================================================

class_counts = df["Class"].value_counts().sort_index()

print("Transaction Distribution:")
print(class_counts)

fig, ax = plt.subplots(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    palette={0: BLUE, 1: PINK},
    legend=False,
    ax=ax
)

ax.set_title("Normal vs Fraud Transactions", fontsize=15, pad=15)
ax.set_xlabel("Transaction Class")
ax.set_ylabel("Number of Transactions")
ax.set_xticks([0, 1], ["Normal", "Fraud"])

fig.tight_layout()
fig.savefig(
    BASE_DIR / "transaction_distribution.png",
    facecolor=BG_COLOR,
    dpi=200,
    bbox_inches="tight"
)
plt.show()
plt.close(fig)


# ==================================================
# 2. TRANSACTION AMOUNT ANALYSIS
# ==================================================

print("\nTransaction Amount Analysis:")
print(df.groupby("Class")["Amount"].describe())

fig, ax = plt.subplots(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    hue="Class",
    palette={0: BLUE, 1: PINK},
    legend=False,
    showfliers=False,
    ax=ax
)

ax.set_title(
    "Transaction Amount: Normal vs Fraud",
    fontsize=15,
    pad=15
)
ax.set_xlabel("Transaction Class")
ax.set_ylabel("Transaction Amount")
ax.set_xticks([0, 1], ["Normal", "Fraud"])

fig.tight_layout()
fig.savefig(
    BASE_DIR / "transaction_amount_analysis.png",
    facecolor=BG_COLOR,
    dpi=200,
    bbox_inches="tight"
)
plt.show()
plt.close(fig)


# ==================================================
# 3. FEATURE CORRELATION WITH FRAUD CLASS
# ==================================================

correlation = df.corr(numeric_only=True)["Class"].drop("Class")
correlation = correlation.sort_values()

print("\nFeature Correlation with Fraud Class:")
print(correlation)

fig, ax = plt.subplots(figsize=(10, 8))

bar_colors = [
    PINK if value < 0 else BLUE
    for value in correlation.values
]

ax.barh(
    correlation.index,
    correlation.values,
    color=bar_colors,
    height=0.7
)

ax.axvline(0, color=TEXT_COLOR, linewidth=0.8, alpha=0.6)

ax.set_title(
    "Feature Correlation with Fraud Class",
    fontsize=15,
    pad=15
)
ax.set_xlabel("Correlation Value")
ax.set_ylabel("Features")

ax.grid(axis="x", alpha=0.3)
ax.grid(axis="y", visible=False)

fig.tight_layout()
fig.savefig(
    BASE_DIR / "feature_correlation.png",
    facecolor=BG_COLOR,
    dpi=200,
    bbox_inches="tight"
)
plt.show()
plt.close(fig)

print("\nAll three EDA graphs generated successfully!")
