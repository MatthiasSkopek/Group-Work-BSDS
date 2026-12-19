from pathlib import Path
HERE = Path(__file__).parent  # repo folder, so the scripts run on any machine
import pandas as pd
import numpy as np

df = pd.read_excel(HERE / 'bsds_telco_customer_churn_train.xlsx')

print("=" * 70)
print("CHURN ANALYSIS BY KEY VARIABLES")
print("=" * 70)

# Overall churn
print(f"\nOVERALL CHURN RATE: {df['churn_value'].mean()*100:.1f}% ({df['churn_value'].sum()} churned / {len(df)} total)")
print(f"Churn label counts:\n{df['churn_label'].value_counts()}")

# Verify churn_label and churn_value are consistent
print(f"\nConsistency check churn_label vs churn_value:")
print(pd.crosstab(df['churn_label'], df['churn_value']))

# Churn by categorical variables
categorical_vars = ['gender', 'senior_citizen', 'partner', 'dependents', 'phone_service',
                    'multiple_lines', 'internet_service', 'online_security', 'online_backup',
                    'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
                    'contract', 'paperless_billing', 'payment_method', 'region']

for var in categorical_vars:
    print(f"\n{'─' * 60}")
    print(f"CHURN RATE BY: {var}")
    print(f"{'─' * 60}")
    ct = df.groupby(var)['churn_value'].agg(['count', 'sum', 'mean'])
    ct['churn_rate_%'] = (ct['mean'] * 100).round(1)
    ct = ct.sort_values('churn_rate_%', ascending=False)
    print(ct.to_string())

# Churn by tenure bands
print(f"\n{'─' * 60}")
print("CHURN RATE BY TENURE BANDS")
print(f"{'─' * 60}")
df['tenure_band'] = pd.cut(df['tenure_months'], bins=[-1, 6, 12, 24, 48, 72], 
                            labels=['0-6 months', '7-12 months', '13-24 months', '25-48 months', '49-72 months'])
ct = df.groupby('tenure_band', observed=True)['churn_value'].agg(['count', 'sum', 'mean'])
ct['churn_rate_%'] = (ct['mean'] * 100).round(1)
print(ct.to_string())

# Churn by monthly charges bands
print(f"\n{'─' * 60}")
print("CHURN RATE BY MONTHLY CHARGES BANDS")
print(f"{'─' * 60}")
df['charges_band'] = pd.cut(df['monthly_charges'], bins=[0, 20, 35, 50, 100], 
                             labels=['<20', '20-35', '35-50', '50+'])
ct = df.groupby('charges_band', observed=True)['churn_value'].agg(['count', 'sum', 'mean'])
ct['churn_rate_%'] = (ct['mean'] * 100).round(1)
print(ct.to_string())

# Churn reason analysis
print(f"\n{'─' * 60}")
print("CHURN REASONS (for churned customers only)")
print(f"{'─' * 60}")
churned = df[df['churn_value'] == 1]
print(churned['churn_reason'].value_counts().to_string())
print(f"\nChurn reasons as % of all churned:")
print((churned['churn_reason'].value_counts(normalize=True) * 100).round(1).to_string())

# CLTV analysis
print(f"\n{'─' * 60}")
print("CLTV ANALYSIS")
print(f"{'─' * 60}")
print(f"CLTV by churn status:")
print(df.groupby('churn_value')['cltv'].agg(['count', 'mean', 'median', 'std']).round(1).to_string())

# Missing total_charges - check tenure
print(f"\n{'─' * 60}")
print("MISSING total_charges - TENURE ANALYSIS")
print(f"{'─' * 60}")
missing_tc = df[df['total_charges'].isnull()]
print(f"Rows with missing total_charges: {len(missing_tc)}")
print(f"Tenure distribution of those rows:")
print(missing_tc['tenure_months'].describe().to_string())
print(f"\nAll have tenure <= 1? {missing_tc['tenure_months'].max()}")

# Cross-tab: contract x internet_service
print(f"\n{'─' * 60}")
print("CHURN RATE: Contract x Internet Service")
print(f"{'─' * 60}")
pivot = df.pivot_table(values='churn_value', index='contract', columns='internet_service', aggfunc='mean')
print((pivot * 100).round(1).to_string())

# Churn by number of add-on services
print(f"\n{'─' * 60}")
print("CHURN RATE BY NUMBER OF ADD-ON SERVICES")
print(f"{'─' * 60}")
addon_cols = ['online_security', 'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies']
df['num_addons'] = (df[addon_cols] == 'Yes').sum(axis=1)
ct = df.groupby('num_addons')['churn_value'].agg(['count', 'sum', 'mean'])
ct['churn_rate_%'] = (ct['mean'] * 100).round(1)
print(ct.to_string())

# Correlation of numeric variables with churn
print(f"\n{'─' * 60}")
print("CORRELATION WITH CHURN")
print(f"{'─' * 60}")
numeric_cols = ['tenure_months', 'monthly_charges', 'total_charges', 'cltv']
for col in numeric_cols:
    corr = df[col].corr(df['churn_value'])
    print(f"  {col}: {corr:.3f}")

# Check for duplicates
print(f"\n{'─' * 60}")
print("DATA QUALITY CHECKS")
print(f"{'─' * 60}")
print(f"Duplicate customer IDs: {df['customerid'].duplicated().sum()}")
print(f"Duplicate full rows: {df.duplicated().sum()}")

# Check total_charges = tenure * monthly_charges consistency
print(f"\nCheck: total_charges ≈ tenure_months * monthly_charges?")
df['expected_total'] = df['tenure_months'] * df['monthly_charges']
df['diff'] = (df['total_charges'] - df['expected_total']).abs()
print(f"Rows where |total - tenure*monthly| > 1: {(df['diff'] > 1).sum()}")
print(f"Rows where |total - tenure*monthly| > 10: {(df['diff'] > 10).sum()}")

# Gender x churn
print(f"\n{'─' * 60}")
print("GENDER x SENIOR x CHURN")
print(f"{'─' * 60}")
pivot = df.pivot_table(values='churn_value', index='gender', columns='senior_citizen', aggfunc='mean')
print((pivot * 100).round(1).to_string())

# Payment method detail
print(f"\n{'─' * 60}")
print("PAYMENT METHOD x CONTRACT churn rates")
print(f"{'─' * 60}")
pivot = df.pivot_table(values='churn_value', index='payment_method', columns='contract', aggfunc='mean')
print((pivot * 100).round(1).to_string())
