import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("cs-training.csv")

# First look
print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nDefault Rate:")
print(df["SeriousDlqin2yrs"].value_counts())
print(f"\nDefault Percentage: {df['SeriousDlqin2yrs'].mean() * 100:.2f}%")
print("\nMissing Values:")
print(df.isnull().sum())

# Fix missing values
df["MonthlyIncome"].fillna(df["MonthlyIncome"].median(), inplace=True)
df["NumberOfDependents"].fillna(df["NumberOfDependents"].median(), inplace=True)

# Drop unnecessary column
df = df.drop("Unnamed: 0", axis=1)

print("Missing values after cleaning:")
print(df.isnull().sum().sum())

# Plot 1 - Default Rate
plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
df["SeriousDlqin2yrs"].value_counts().plot(kind="bar", color=["steelblue", "red"])
plt.title("Default vs Non-Default")
plt.xlabel("0 = Paid | 1 = Defaulted")
plt.xticks(rotation=0)

# Plot 2 - Age Distribution
plt.subplot(1, 3, 2)
df[df["SeriousDlqin2yrs"]==0]["age"].hist(bins=30, alpha=0.7, color="steelblue", label="Paid")
df[df["SeriousDlqin2yrs"]==1]["age"].hist(bins=30, alpha=0.7, color="red", label="Defaulted")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.legend()

# Plot 3 - Monthly Income
plt.subplot(1, 3, 3)
df[df["SeriousDlqin2yrs"]==0]["MonthlyIncome"].clip(0, 20000).hist(bins=30, alpha=0.7, color="steelblue", label="Paid")
df[df["SeriousDlqin2yrs"]==1]["MonthlyIncome"].clip(0, 20000).hist(bins=30, alpha=0.7, color="red", label="Defaulted")
plt.title("Monthly Income Distribution")
plt.xlabel("Monthly Income")
plt.legend()

plt.tight_layout()
plt.savefig("08_credit_risk_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("Chart saved!")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Features and target
X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])
print("Defaults in test:", y_test.sum())

# Train
print("\nTraining model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("\n=== CREDIT RISK MODEL RESULTS ===")
print(classification_report(y_test, y_pred, target_names=["Paid Back", "Defaulted"]))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Paid Back", "Defaulted"],
            yticklabels=["Paid Back", "Defaulted"])
plt.title("Confusion Matrix — Credit Risk Model", fontsize=14)
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("09_credit_risk_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("Confusion matrix saved!")

# Feature Importance
importances = model.feature_importances_
feature_names = X.columns.tolist()

# Sort by importance
fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
fi_df = fi_df.sort_values("Importance", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(fi_df["Feature"], fi_df["Importance"], color="crimson")
plt.title("Feature Importance — Credit Risk Model", fontsize=14)
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("10_credit_risk_features.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nTop Risk Factors:")
for _, row in fi_df.sort_values("Importance", ascending=False).iterrows():
    print(f"{row['Feature']}: {row['Importance']:.3f}")