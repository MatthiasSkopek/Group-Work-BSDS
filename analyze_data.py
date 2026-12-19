from pathlib import Path
HERE = Path(__file__).parent  # repo folder, so the scripts run on any machine
import pandas as pd
import numpy as np

# Read the Excel file
df = pd.read_excel(HERE / 'bsds_telco_customer_churn_train.xlsx')

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumn names ({len(df.columns)}):")
for i, col in enumerate(df.columns):
    print(f"  {i+1:2d}. {col}")

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)
print(df.dtypes.to_string())

print("\n" + "=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 250)
print(df.head().to_string())

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0].to_string())
if missing_df['Missing Count'].sum() == 0:
    print("No missing values found.")

print("\n" + "=" * 60)
print("UNIQUE VALUES PER COLUMN (for categoricals)")
print("=" * 60)
for col in df.columns:
    n_unique = df[col].nunique()
    if n_unique <= 20:
        print(f"\n{col} ({n_unique} unique): {sorted(df[col].dropna().unique().tolist())}")
    else:
        print(f"\n{col} ({n_unique} unique) - too many to list")

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS (numeric)")
print("=" * 60)
print(df.describe().to_string())

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS (categorical)")
print("=" * 60)
print(df.describe(include=['object']).to_string())
