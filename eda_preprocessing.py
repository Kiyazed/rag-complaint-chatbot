import pandas as pd
import numpy as np
import re
from pathlib import Path

print("Loading data...")
df = pd.read_csv('data/raw/complaints.csv')
print(f"Loaded {len(df):,} records")

print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst row:\n{df.iloc[0]}")


print(f"\nProduct distribution:\n{df['product'].value_counts()}")

print("\nFiltering to 4 target products...")
target_products = ['Credit Card', 'Personal Loan', 'Savings Account', 'Money Transfer']
df_filtered = df[df['product'].isin(target_products)]

df_filtered = df_filtered[df_filtered['consumer_complaint_narrative'].notna()]
df_filtered = df_filtered[df_filtered['consumer_complaint_narrative'].str.strip() != '']

print(f"Filtered: {len(df_filtered):,} records (from {len(df):,})")

print("\nSaving...")
df_filtered.to_csv('data/filtered_complaints.csv', index=False)
print("✅ Done! Saved to: data/filtered_complaints.csv")