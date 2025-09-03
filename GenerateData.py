import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Parameters
n_total = 5_000_000        # total number of transactions
fraud_ratio = 0.01         # ~1% fraud
n_fraud = int(n_total * fraud_ratio)
n_normal = n_total - n_fraud
start_date = datetime(2024, 1, 1)

# Reproducibility
np.random.seed(42)

# Normal transactions
user_ids_normal = np.random.randint(1000, 5000, n_normal)
amounts_normal = np.random.normal(loc=50, scale=20, size=n_normal).clip(min=1)  # typical range
times_normal = [start_date + timedelta(minutes=np.random.randint(0, 60*24*90)) for _ in range(n_normal)]
merchants_normal = np.random.choice(
    ['Amazon', 'Walmart', 'Apple', 'Netflix', 'Uber', 'eBay', 'Target', 'Starbucks'], 
    n_normal
)

# Fraudulent transactions
user_ids_fraud = np.random.randint(1000, 5000, n_fraud)
amounts_fraud = np.random.normal(loc=1500, scale=700, size=n_fraud).clip(min=200)  # unusually high
times_fraud = [start_date + timedelta(minutes=np.random.randint(0, 60*24*90)) for _ in range(n_fraud)]
merchants_fraud = np.random.choice(
    ['SuspiciousStore', 'DarkWebVendor', 'UnknownMerchant'], 
    n_fraud
)

# Combine into one dataset
data = pd.DataFrame({
    'user_id': np.concatenate([user_ids_normal, user_ids_fraud]),
    'amount': np.concatenate([amounts_normal, amounts_fraud]),
    'merchant': np.concatenate([merchants_normal, merchants_fraud]),
    'timestamp': np.concatenate([times_normal, times_fraud]),
    'normal': [1]*n_normal + [-1]*n_fraud  # keep for evaluation
})

# Shuffle
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
data.to_csv("large_synthetic_transactions.csv", index=False)

print("Large dataset generated: large_synthetic_transactions.csv")
print(data.head())
print(f"Dataset size: {len(data):,} rows")