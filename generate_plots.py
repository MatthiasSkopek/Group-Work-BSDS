from pathlib import Path
HERE = Path(__file__).parent  # repo folder, so the scripts run on any machine
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Setup
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

output_dir = HERE / 'plots'
os.makedirs(output_dir, exist_ok=True)

df = pd.read_excel(HERE / 'bsds_telco_customer_churn_train.xlsx')

# Color palette
churn_colors = {'No': '#2ecc71', 'Yes': '#e74c3c'}
bar_colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

# ============================================================
# PHASE 1 PLOTS
# ============================================================

# V1: Churn distribution
fig, ax = plt.subplots(figsize=(7, 5))
counts = df['churn_label'].value_counts()
bars = ax.bar(counts.index, counts.values, color=[churn_colors['No'], churn_colors['Yes']], edgecolor='black', linewidth=0.8)
for bar, count in zip(bars, counts.values):
    pct = count / len(df) * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30, f'{count}\n({pct:.1f}%)',
            ha='center', va='bottom', fontweight='bold', fontsize=12)
ax.set_ylabel('Number of Customers')
ax.set_title('Customer Churn Distribution\n(Overall churn rate: 26.5%)', fontweight='bold', fontsize=13)
ax.set_ylim(0, max(counts.values) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/V1_churn_distribution.png', dpi=150)
plt.close()

# V2: Tenure distribution (histogram, colored by churn)
fig, ax = plt.subplots(figsize=(11, 6))
bins = np.arange(0, 78, 3)
ax.hist([df[df['churn_label'] == 'No']['tenure_months'], df[df['churn_label'] == 'Yes']['tenure_months']],
        bins=bins, label=['Stayed (No churn)', 'Churned (Yes)'], color=[churn_colors['No'], churn_colors['Yes']],
        alpha=0.75, edgecolor='black', linewidth=0.3)
ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Number of Customers')
ax.set_title('Tenure Distribution by Churn Status\n(Churned customers concentrated at low tenure)', fontweight='bold', fontsize=13)
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig(f'{output_dir}/V2_tenure_distribution.png', dpi=150)
plt.close()

# V3: Churn rate by contract type
fig, ax = plt.subplots(figsize=(8, 5))
ct = df.groupby('contract')['churn_value'].mean().sort_values(ascending=False) * 100
order = ct.index.tolist()
bars = ax.bar(order, ct.values, color=bar_colors[:3], edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, ct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=13)
# Add count labels
for i, (cat, val) in enumerate(ct.items()):
    n = (df['contract'] == cat).sum()
    ax.text(i, 2, f'n={n}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')
ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Contract Type\n(Month-to-month churns 15x more than Two year)', fontweight='bold', fontsize=13)
ax.set_ylim(0, max(ct.values) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/V3_churn_by_contract.png', dpi=150)
plt.close()

# ============================================================
# PHASE 2 PLOTS
# ============================================================

# P1: Churn rate by tenure band
fig, ax = plt.subplots(figsize=(9, 5))
df['tenure_band'] = pd.cut(df['tenure_months'], bins=[-1, 6, 12, 24, 48, 72],
                            labels=['0–6 months', '7–12 months', '13–24 months', '25–48 months', '49–72 months'])
ct = df.groupby('tenure_band', observed=True)['churn_value'].mean() * 100
bars = ax.bar(ct.index.astype(str), ct.values, color=sns.color_palette("RdYlGn_r", len(ct)), edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, ct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f'{val:.1f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=12)
for i, (cat, val) in enumerate(ct.items()):
    n = (df['tenure_band'] == cat).sum()
    ax.text(i, 2, f'n={n}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')
ax.set_ylabel('Churn Rate (%)')
ax.set_xlabel('Tenure Band')
ax.set_title('Churn Rate by Tenure Band\n(First 6 months = highest risk at 52.6%)', fontweight='bold', fontsize=13)
ax.set_ylim(0, max(ct.values) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/P1_churn_by_tenure_band.png', dpi=150)
plt.close()

# P2: Churn rate by internet service type
fig, ax = plt.subplots(figsize=(8, 5))
ct = df.groupby('internet_service')['churn_value'].mean().sort_values(ascending=False) * 100
order = ct.index.tolist()
bars = ax.bar(order, ct.values, color=['#e74c3c', '#f39c12', '#2ecc71'], edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, ct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f'{val:.1f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=13)
for i, (cat, val) in enumerate(ct.items()):
    n = (df['internet_service'] == cat).sum()
    ax.text(i, 2, f'n={n}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')
ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Internet Service Type\n(Fiber optic churns 2.2x more than DSL)', fontweight='bold', fontsize=13)
ax.set_ylim(0, max(ct.values) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/P2_churn_by_internet.png', dpi=150)
plt.close()

# P3: Churn rate by payment method
fig, ax = plt.subplots(figsize=(10, 5))
ct = df.groupby('payment_method')['churn_value'].mean().sort_values(ascending=False) * 100
bars = ax.bar(range(len(ct)), ct.values, color=sns.color_palette("RdYlGn_r", len(ct)), edgecolor='black', linewidth=0.8)
ax.set_xticks(range(len(ct)))
ax.set_xticklabels([m.replace(' (automatic)', '\n(automatic)') for m in ct.index], fontsize=10)
for bar, val in zip(bars, ct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f'{val:.1f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=12)
for i, (cat, val) in enumerate(ct.items()):
    n = (df['payment_method'] == cat).sum()
    ax.text(i, 2, f'n={n}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')
ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Payment Method\n(Online bank transfer = 3x higher churn than automatic methods)', fontweight='bold', fontsize=13)
ax.set_ylim(0, max(ct.values) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/P3_churn_by_payment.png', dpi=150)
plt.close()

# P4: Add-on services grouped bar chart
fig, ax = plt.subplots(figsize=(12, 6))
addon_cols = ['online_security', 'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies']
addon_labels = ['Online\nSecurity', 'Online\nBackup', 'Device\nProtection', 'Tech\nSupport', 'Streaming\nTV', 'Streaming\nMovies']

yes_rates = []
no_rates = []
for col in addon_cols:
    subset = df[df[col] != 'No internet service']
    yes_rates.append(subset[subset[col] == 'Yes']['churn_value'].mean() * 100)
    no_rates.append(subset[subset[col] == 'No']['churn_value'].mean() * 100)

x = np.arange(len(addon_cols))
width = 0.35
bars1 = ax.bar(x - width/2, no_rates, width, label='No add-on', color='#e74c3c', edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x + width/2, yes_rates, width, label='Has add-on', color='#2ecc71', edgecolor='black', linewidth=0.5)

for bar, val in zip(bars1, no_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar, val in zip(bars2, yes_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Add delta labels
deltas = [n - y for n, y in zip(no_rates, yes_rates)]
for i, d in enumerate(deltas):
    ax.text(i, max(no_rates[i], yes_rates[i]) + 4, f'Δ {d:.0f} pp', ha='center', fontsize=8, style='italic', color='#555')

ax.set_ylabel('Churn Rate (%)')
ax.set_xticks(x)
ax.set_xticklabels(addon_labels)
ax.set_title('Churn Rate: Add-on Services (Yes vs No)\n(Security, Backup, Protection, Tech Support show 15–28 pp churn reduction)', fontweight='bold', fontsize=12)
ax.legend(loc='upper right')
ax.set_ylim(0, max(no_rates) * 1.25)
plt.tight_layout()
plt.savefig(f'{output_dir}/P4_churn_by_addons.png', dpi=150)
plt.close()

# P5: Monthly charges distribution by churn (box plot + histogram overlay)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Box plot
ax1 = axes[0]
bp = ax1.boxplot([df[df['churn_label'] == 'No']['monthly_charges'], df[df['churn_label'] == 'Yes']['monthly_charges']],
                  tick_labels=['Stayed', 'Churned'], patch_artist=True, widths=0.5)
bp['boxes'][0].set_facecolor(churn_colors['No'])
bp['boxes'][1].set_facecolor(churn_colors['Yes'])
for box in bp['boxes']:
    box.set_alpha(0.7)
ax1.set_ylabel('Monthly Charges (€)')
ax1.set_title('Monthly Charges Distribution\nby Churn Status', fontweight='bold', fontsize=12)

# Right: Overlaid histogram
ax2 = axes[1]
ax2.hist([df[df['churn_label'] == 'No']['monthly_charges'], df[df['churn_label'] == 'Yes']['monthly_charges']],
         bins=30, label=['Stayed', 'Churned'], color=[churn_colors['No'], churn_colors['Yes']], alpha=0.7, edgecolor='black', linewidth=0.3)
ax2.set_xlabel('Monthly Charges (€)')
ax2.set_ylabel('Number of Customers')
ax2.set_title('Monthly Charges Distribution\n(Histogram by Churn Status)', fontweight='bold', fontsize=12)
ax2.legend()

plt.suptitle('Monthly Charges vs Churn\n(Churned customers skew toward higher charges, median ~€35 vs ~€30)', fontweight='bold', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(f'{output_dir}/P5_monthly_charges_vs_churn.png', dpi=150, bbox_inches='tight')
plt.close()

# P6: Heatmap - Contract x Internet Service
fig, ax = plt.subplots(figsize=(8, 5))
pivot = df.pivot_table(values='churn_value', index='contract', columns='internet_service', aggfunc='mean') * 100
# Reorder
pivot = pivot[['No', 'DSL', 'Fiber optic']]
pivot = pivot.loc[['Month-to-month', 'One year', 'Two year']]
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn_r', center=26.5, ax=ax,
            cbar_kws={'label': 'Churn Rate (%)'}, linewidths=1, linecolor='white', annot_kws={'fontsize': 12, 'fontweight': 'bold'})
ax.set_title('Churn Rate Heatmap: Contract × Internet Service\n(Worst cell: Month-to-month + Fiber optic = 54.8%)', fontweight='bold', fontsize=13)
ax.set_xlabel('Internet Service')
ax.set_ylabel('Contract Type')
plt.tight_layout()
plt.savefig(f'{output_dir}/P6_heatmap_contract_internet.png', dpi=150)
plt.close()

# P7: Churn rate by number of add-ons
fig, ax = plt.subplots(figsize=(9, 5))
df['num_addons'] = (df[addon_cols] == 'Yes').sum(axis=1)
ct = df.groupby('num_addons')['churn_value'].agg(['count', 'mean'])
ct['rate'] = ct['mean'] * 100
bars = ax.bar(ct.index, ct['rate'], color=sns.color_palette("RdYlGn_r", len(ct)), edgecolor='black', linewidth=0.8)
for bar, (idx, row) in zip(bars, ct.iterrows()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f'{row["rate"]:.1f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax.text(bar.get_x() + bar.get_width()/2, 2, f'n={int(row["count"])}', ha='center', va='bottom', fontsize=8, color='white', fontweight='bold')
ax.set_xlabel('Number of Add-on Services')
ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Number of Add-on Services\n(U-shape: 1 add-on = highest risk at 44.4%, 6 add-ons = lowest at 7.4%)', fontweight='bold', fontsize=12)
ax.set_xticks(range(7))
ax.set_ylim(0, max(ct['rate']) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/P7_churn_by_num_addons.png', dpi=150)
plt.close()

# P8: Top 10 Churn Reasons
fig, ax = plt.subplots(figsize=(10, 6))
churned = df[df['churn_value'] == 1]
reasons = churned['churn_reason'].value_counts().head(10)
colors_reasons = ['#e74c3c' if 'Competitor' in r else '#f39c12' if 'ttitude' in r or 'xpertise' in r or ' dissatisfaction' in r else '#95a5a6' for r in reasons.index]
bars = ax.barh(range(len(reasons)), reasons.values, color=colors_reasons, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(reasons)))
ax.set_yticklabels(reasons.index, fontsize=10)
ax.invert_yaxis()
for bar, val in zip(bars, reasons.values):
    pct = val / len(churned) * 100
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, f'{val} ({pct:.1f}%)',
            va='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Number of Churned Customers')
ax.set_title('Top 10 Churn Reasons\n(Red = Competitor, Orange = Service/Support, Gray = Other)', fontweight='bold', fontsize=12)
ax.set_xlim(0, max(reasons.values) * 1.25)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#e74c3c', label='Competitor-related'),
                   Patch(facecolor='#f39c12', label='Service/Support quality'),
                   Patch(facecolor='#95a5a6', label='Other')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(f'{output_dir}/P8_top_churn_reasons.png', dpi=150)
plt.close()

# P9 (bonus): Churn rate by demographics - senior, partner, dependents
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

demo_vars = [('senior_citizen', 'Senior Citizen'), ('partner', 'Has Partner'), ('dependents', 'Has Dependents')]
for idx, (var, title) in enumerate(demo_vars):
    ax = axes[idx]
    ct = df.groupby(var)['churn_value'].mean() * 100
    bars = ax.bar(ct.index, ct.values, color=[churn_colors['No'] if v == 'No' else '#e74c3c' for v in ct.index],
                  edgecolor='black', linewidth=0.8)
    for bar, val in zip(bars, ct.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f'{val:.1f}%',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    for i, (cat, val) in enumerate(ct.items()):
        n = (df[var] == cat).sum()
        ax.text(i, 2, f'n={n}', ha='center', va='bottom', fontsize=8, color='white', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_ylabel('Churn Rate (%)')
    ax.set_ylim(0, max(ct.values) * 1.25)

plt.suptitle('Churn Rate by Demographics\n(Seniors, singles, and customers without dependents are at higher risk)', fontweight='bold', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(f'{output_dir}/P9_churn_by_demographics.png', dpi=150, bbox_inches='tight')
plt.close()

# P10 (bonus): Paperless billing churn
fig, ax = plt.subplots(figsize=(7, 5))
ct = df.groupby('paperless_billing')['churn_value'].mean() * 100
bars = ax.bar(ct.index, ct.values, color=['#2ecc71', '#e74c3c'], edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, ct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, f'{val:.1f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=13)
for i, (cat, val) in enumerate(ct.items()):
    n = (df['paperless_billing'] == cat).sum()
    ax.text(i, 2, f'n={n}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')
ax.set_ylabel('Churn Rate (%)')
ax.set_title('Churn Rate by Paperless Billing\n(Paperless users churn 2x more — possible demographic confound)', fontweight='bold', fontsize=13)
ax.set_ylim(0, max(ct.values) * 1.2)
plt.tight_layout()
plt.savefig(f'{output_dir}/P10_churn_by_paperless.png', dpi=150)
plt.close()

# ============================================================
# SUMMARY: List all generated plots
# ============================================================
print("Generated plots:")
for f in sorted(os.listdir(output_dir)):
    if f.endswith('.png'):
        print(f"  {output_dir}/{f}")
print(f"\nTotal: {len([f for f in os.listdir(output_dir) if f.endswith('.png')])} plots")
