import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ---------------------------
# Parameters
# ---------------------------
n_total = 2_500_000        # total number of transactions
fraud_ratio = 0.01         # ~1% fraud
n_fraud = int(n_total * fraud_ratio)
n_normal = n_total - n_fraud
start_date = datetime(2024, 1, 1)

# ---------------------------
# Normal transactions
# ---------------------------
user_ids_normal = np.random.randint(1, 10000, n_normal)
amounts_normal = np.random.normal(loc=50, scale=30, size=n_normal).clip(min=1)
timestamps_normal = [start_date + timedelta(minutes=np.random.randint(0, 60*24*365)) for _ in range(n_normal)]
merchants_normal = np.random.choice(
    ['Amazon', 'Walmart', 'Apple', 'Netflix', 'Uber', 'eBay', 'Target', 'Starbucks'], 
    n_normal
)

# ---------------------------
# Fraud transactions (subtly different)
# ---------------------------
user_ids_fraud = np.random.randint(1, 10000, n_fraud)
amounts_fraud = np.random.normal(loc=125, scale=100, size=n_fraud).clip(min=10)
timestamps_fraud = [start_date + timedelta(minutes=np.random.randint(0, 60*24*365)) for _ in range(n_fraud)]
merchants_fraud = np.random.choice(
    ['Amazon', 'Walmart', 'Apple', 'SuspiciousStore'],  # mix normal + suspicious
    n_fraud
)

# ---------------------------
# Combine into a single DataFrame
# ---------------------------
df_normal = pd.DataFrame({
    'user_id': user_ids_normal,
    'amount': amounts_normal,
    'timestamp': timestamps_normal,
    'merchant': merchants_normal,
    'normal': 1  # normal
})

df_fraud = pd.DataFrame({
    'user_id': user_ids_fraud,
    'amount': amounts_fraud,
    'timestamp': timestamps_fraud,
    'merchant': merchants_fraud,
    'normal': -1  # fraud
})

df = pd.concat([df_normal, df_fraud], ignore_index=True)

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ---------------------------
# Convert timestamp to numeric for modeling
# ---------------------------
df['num_timestamp'] = df['timestamp'].apply(lambda x: (x - start_date).total_seconds())

# ---------------------------
# Save dataset
# ---------------------------
df.to_csv("synthetic_easy_fraud_5M.csv", index=False)
print("Dataset created with shape:", df.shape)
print(df.head())
