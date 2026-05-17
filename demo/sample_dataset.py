"""Sample dataset description for ModelForge demo."""
import pandas as pd
import numpy as np

# Generate a sample dataset for classification task
np.random.seed(42)
n_samples = 1000

data = {
    "age": np.random.randint(18, 70, n_samples),
    "income": np.random.lognormal(10, 1, n_samples).astype(int),
    "education_years": np.random.randint(8, 22, n_samples),
    "credit_score": np.random.randint(300, 850, n_samples),
    "loan_amount": np.random.lognormal(10, 0.5, n_samples).astype(int),
    "employment_years": np.random.randint(0, 40, n_samples),
    "debt_ratio": np.random.uniform(0, 1, n_samples),
    "num_credit_lines": np.random.randint(0, 20, n_samples),
    "recent_inquiries": np.random.randint(0, 15, n_samples),
    "home_ownership": np.random.choice(["OWN", "MORTGAGE", "RENT"], n_samples),
    "loan_purpose": np.random.choice(["debt_consolidation", "home_improvement", "education", "medical", "other"], n_samples),
    "region": np.random.choice(["northeast", "southeast", "midwest", "west"], n_samples),
    "application_date": pd.date_range("2023-01-01", periods=n_samples, freq="h"),
}

df = pd.DataFrame(data)

# Target: loan approved or not (with some realistic logic)
approval_prob = (
    0.3
    + 0.2 * (df["credit_score"] > 650).astype(float)
    + 0.15 * (df["income"] > 50000).astype(float)
    + 0.1 * (df["employment_years"] > 5).astype(float)
    - 0.1 * (df["debt_ratio"] > 0.5).astype(float)
)
df["approved"] = (np.random.random(n_samples) < approval_prob).astype(int)

print(f"Dataset shape: {df.shape}")
print(f"Approval rate: {df['approved'].mean():.2%}")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nSample rows:\n{df.head()}")

# Save to CSV for demo
df.to_csv("demo/loan_dataset.csv", index=False)
print("\nDataset saved to demo/loan_dataset.csv")
