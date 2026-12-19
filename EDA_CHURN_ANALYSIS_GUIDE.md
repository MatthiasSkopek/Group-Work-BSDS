# Telco Customer Churn — EDA Analysis Guide

**Dataset:** `bsds_telco_customer_churn_train.xlsx`
**Size:** 4,931 rows x 26 columns
**Target variable:** `churn_value` (0 = stayed, 1 = churned) — also available as `churn_label` (Yes/No), perfectly consistent
**Overall churn rate:** **26.5%** (1,309 churned / 4,931 total)
**Market:** Austria only (single country)

---

## 1. Variable Inventory & Classification

### Identifier (drop from modeling)
| Column | Notes |
|---|---|
| `customerid` | Unique per row. No predictive value. Drop. |

### Target / Leakage Risk (handle with care)
| Column | Notes |
|---|---|
| `churn_value` | **Target.** 0/1 integer. Use this for modeling. |
| `churn_label` | String version of target. Redundant — drop one. |
| `churn_reason` | Only filled for churned customers (1,309 rows). **Post-churn data = leakage.** Exclude from features. Useful only for EDA commentary. |
| `cltv` | Customer Lifetime Value. **Likely leakage** — it is computed using churn outcome. Investigate before using as a feature. Safer to exclude. |

### Demographics (categorical)
| Column | Values | Churn Signal Strength |
|---|---|---|
| `gender` | Male / Female | Weak (27.5% vs 25.6%) |
| `senior_citizen` | Yes / No | **Strong** (41.1% vs 23.8%) |
| `partner` | Yes / No | **Strong** (19.5% vs 33.3%) |
| `dependents` | Yes / No | **Very Strong** (6.8% vs 32.5%) |
| `country` | Austria only | **Constant — drop** (zero variance) |
| `region` | 9 Austrian states | Weak-to-moderate (21.5%–31.3%) |

### Account & Contract (categorical)
| Column | Values | Churn Signal Strength |
|---|---|---|
| `contract` | Month-to-month / One year / Two year | **Very Strong** (43.0% / 10.4% / 2.9%) |
| `paperless_billing` | Yes / No | **Strong** (33.3% vs 16.9%) |
| `payment_method` | 4 methods (see below) | **Very Strong** (45.3% to 15.4%) |
| `tenure_months` | 0–72 (numeric) | **Very Strong** (negative correlation -0.35) |

### Services (categorical)
| Column | Values | Churn Signal Strength |
|---|---|---|
| `phone_service` | Yes / No | Weak (26.8% vs 24.2%) |
| `multiple_lines` | Yes / No / No phone service | Weak (29.3% / 24.6% / 24.2%) |
| `internet_service` | Fiber optic / DSL / No | **Very Strong** (41.9% / 18.9% / 7.6%) |

### Add-on Services (categorical, 3 levels each: Yes / No / No internet service)
| Column | No → churn% | Yes → churn% | Signal |
|---|---|---|---|
| `online_security` | 42.0% | 14.5% | **Very Strong** |
| `online_backup` | 39.5% | 22.0% | **Strong** |
| `device_protection` | 38.3% | 23.4% | **Strong** |
| `tech_support` | 41.7% | 15.5% | **Very Strong** |
| `streaming_tv` | 32.8% | 30.8% | Weak |
| `streaming_movies` | 33.6% | 30.1% | Weak |

### Financial (numeric)
| Column | Range | Mean | Notes |
|---|---|---|---|
| `monthly_charges` | 9.07 – 58.80 | 32.17 | Positive correlation with churn (+0.20) |
| `total_charges` | 9.34 – 4,314.61 | 1,130.77 | 11 missing values (all tenure=0). Negative correlation (-0.19) |

---

## 2. Phase 1 — Descriptives & Data Familiarization

### Deliverable 1a: Data Types & Class Balance

Create a summary table:

| Check | What to report |
|---|---|
| Row/column count | 4,931 x 26 |
| Numeric columns | `tenure_months`, `monthly_charges`, `total_charges`, `churn_value`, `cltv` |
| Categorical columns | 20 string columns (demographics, services, contract, payment) |
| Missing values | `total_charges`: 11 rows (0.22%), all with `tenure_months = 0`. `churn_reason`: 3,622 missing (expected — only for churned) |
| Duplicates | 0 duplicate customer IDs, 0 duplicate rows |
| Class balance | **73.5% No churn / 26.5% Yes churn** — moderately imbalanced, manageable |

### Deliverable 1b: 2–3 Simple Visuals

| # | Graph | Type | Variables | Why |
|---|---|---|---|---|
| **V1** | **Churn distribution** | Bar chart (count or %) | `churn_label` | Establish baseline: ~26.5% churn rate. Shows class balance. |
| **V2** | **Tenure distribution** | Histogram | `tenure_months` | Bimodal pattern expected: spike at low tenure (new customers) and at 72 months (loyal). Overlay churned vs. retained if possible. |
| **V3** | **Churn rate by contract type** | Bar chart | `contract` (x) vs `churn_value` mean (y) | The single strongest categorical predictor. Month-to-month = 43%, Two year = 2.9%. |

### Deliverable 1c: Key Initial Observations (one paragraph)

> The dataset contains 4,931 Austrian telecom customers with a 26.5% churn rate. The most striking pattern is the overwhelming effect of contract type: month-to-month customers churn at 43% while two-year contract customers churn at under 3%. Tenure shows a strong inverse relationship with churn (new customers in their first 6 months churn at over 50%). Several columns require careful handling before modeling: `churn_reason` and `cltv` are post-outcome variables and must be excluded as features to avoid leakage; `country` is constant and carries no information; `total_charges` has 11 missing values all corresponding to brand-new customers (tenure = 0). The add-on services (online security, tech support) show strong protective effects against churn, suggesting upsell/cross-sell as a retention lever.

---

## 3. Phase 2 — Exploratory Data Analysis (EDA)

### 3a. Target Relationships — Priority Matrix

Ranked by observed churn-rate spread (business impact):

| Rank | Variable | Churn Rate Spread | Business Interpretation |
|---|---|---|---|
| 1 | `contract` | 43.0% → 2.9% (40 pp gap) | **#1 retention lever.** Push customers from month-to-month to annual contracts. |
| 2 | `tenure_months` | 52.6% (0–6 mo) → 9.4% (49–72 mo) | **Onboarding risk.** First 6 months are critical. |
| 3 | `internet_service` | 41.9% (Fiber) vs 7.6% (None) | Fiber customers churn 2.2x more. Possible service quality issue with fiber. |
| 4 | `payment_method` | 45.3% (Online bank transfer) → 15.4% (Credit card) | Online bank transfer users churn 3x more. Investigate payment friction. |
| 5 | `online_security` | 42.0% (No) vs 14.5% (Yes) | Add-on services reduce churn by ~28 pp. Upsell opportunity. |
| 6 | `tech_support` | 41.7% (No) vs 15.5% (Yes) | Same pattern — support add-on is protective. |
| 7 | `dependents` | 32.5% (No) vs 6.8% (Yes) | Customers with dependents are far more loyal. Family plans? |
| 8 | `senior_citizen` | 41.1% (Yes) vs 23.8% (No) | Seniors churn 1.7x more. May need simplified service/support. |
| 9 | `partner` | 33.3% (No) vs 19.5% (Yes) | Single customers churn more. Household bundling opportunity. |
| 10 | `paperless_billing` | 33.3% (Yes) vs 16.9% (No) | Paradox: paperless users churn more. Possibly younger/price-sensitive segment. |
| 11 | `monthly_charges` | 11.9% (<$20) → 37.5% ($35–50) | Higher bills = more churn, but non-linear (drops at $50+). |
| 12 | `online_backup` / `device_protection` | ~39% vs ~23% | Moderate protective effect. |
| 13 | `streaming_tv` / `streaming_movies` | ~33% vs ~31% | Weak effect — entertainment add-ons don't drive retention. |
| 14 | `gender` / `phone_service` / `multiple_lines` / `region` | <5 pp spread | Weak individual signals. |

### 3b. Recommended Plots (5–7 graphs)

| # | Graph Title | Chart Type | X-axis | Y-axis | Color/Grouping | Key Takeaway to Write Under It |
|---|---|---|---|---|---|---|
| **P1** | Churn Rate by Tenure Band | Bar chart | Tenure band (0–6, 7–12, 13–24, 25–48, 49–72 months) | Churn rate % | — | Churn drops monotonically from 52.6% to 9.4%. The first 6 months are the danger zone — invest in onboarding. |
| **P2** | Churn Rate by Contract Type | Bar chart | `contract` (Month-to-month, One year, Two year) | Churn rate % | — | 43% vs 10% vs 3%. Contract length is the strongest single predictor. Incentivize annual upgrades. |
| **P3** | Churn Rate by Internet Service Type | Bar chart | `internet_service` (Fiber optic, DSL, No) | Churn rate % | — | Fiber optic churns at 41.9% — more than double DSL (18.9%). Possible fiber service quality issue. |
| **P4** | Churn Rate by Payment Method | Bar chart | `payment_method` (4 methods, sorted by churn rate) | Churn rate % | — | Online bank transfer = 45.3% churn vs ~15–20% for automatic methods. Payment friction or demographic confound? |
| **P5** | Churn Rate: Add-on Services (Yes vs No) | Grouped bar chart | 6 add-on columns (`online_security`, `online_backup`, `device_protection`, `tech_support`, `streaming_tv`, `streaming_movies`) | Churn rate % | `Yes` vs `No` (exclude "No internet service") | Security, backup, protection, and tech support all show 15–25 pp churn reduction. Streaming add-ons barely matter. Bundle the right add-ons. |
| **P6** | Monthly Charges Distribution by Churn Status | Overlaid histogram or box plot | `monthly_charges` | Density / count | `churn_label` (Yes/No) | Churned customers skew toward higher monthly charges. But the 50+ band drops — check if high-charge customers are on long contracts. |
| **P7** | Churn Rate: Contract × Internet Service Heatmap | Heatmap | `contract` (rows) | `internet_service` (columns) | Cell color = churn rate % | The worst cell is Month-to-month + Fiber optic at **54.8%**. This combination is the highest-risk segment. |
| **P8** (bonus) | Churn Rate by Number of Add-ons | Bar chart | Count of "Yes" add-ons (0–6) | Churn rate % | — | U-shaped: 1 add-on = 44.4% (highest!), 6 add-ons = 7.4% (lowest). Suggests partial adoption is risky — either go all-in or stay minimal. |
| **P9** (bonus) | Top 10 Churn Reasons | Horizontal bar chart | `churn_reason` (top 10 by count) | Count or % of churned | — | Competitor pricing/speeds dominate (~35% combined). Support attitude is #2 (~17%). Actionable: improve support quality and monitor competitor offers. |

### 3c. Data Issues & Proposed Fixes

| # | Issue | Severity | Details | Proposed Fix |
|---|---|---|---|---|
| 1 | **Target leakage: `churn_reason`** | **Critical** | Only populated for churned customers (1,309/4,931). Using it as a feature would leak the target. | **Exclude from modeling.** Use only for EDA commentary and post-hoc analysis. |
| 2 | **Target leakage: `cltv`** | **Critical** | Customer Lifetime Value is typically computed as expected future revenue, which depends on churn probability. Using it as a feature is circular. | **Exclude from modeling features.** Can be used as a business-weighting variable (prioritize high-CLTV customers for retention). |
| 3 | **Missing `total_charges`** | Low | 11 rows (0.22%), all with `tenure_months = 0`. These are brand-new customers where total charges haven't accumulated yet. | Impute with `monthly_charges * tenure_months` (= ~0 for new customers) or simply `monthly_charges`. Alternatively drop these 11 rows. |
| 4 | **Constant column: `country`** | Low | All rows = "Austria". Zero variance, no predictive power. | **Drop** from modeling. |
| 5 | **Identifier: `customerid`** | Low | Unique per row. No predictive value but useful for joining/validation. | **Drop** from features. Keep as index if needed. |
| 6 | **`total_charges` ≠ `tenure_months` × `monthly_charges`** | Medium | 4,334 rows differ by >1. Possible explanations: mid-cycle changes, promotions, one-time fees, or data entry errors. | Investigate a few examples. Consider using `tenure_months` and `monthly_charges` as separate features and dropping `total_charges`, or derive `avg_monthly_charge = total_charges / tenure_months` as a new feature. |
| 7 | **"No internet service" as a category** | Medium | 6 add-on columns use "No internet service" as a third level, which conflates two things: (a) customer has no internet, (b) customer has internet but declined the add-on. | For modeling, consider encoding add-ons as binary (Yes=1, No/No internet=0) separately from `internet_service`. Or keep 3-level encoding with one-hot. |
| 8 | **Class imbalance** | Low | 26.5% churn is not severely imbalanced but worth noting. | Use stratified train/test split. Consider `class_weight='balanced'` or SMOTE if model performance on churned class is poor. |
| 9 | **`churn_label` vs `churn_value` redundancy** | Low | Perfectly consistent duplicates of the target. | Keep `churn_value` (numeric) for modeling, drop `churn_label`. |
| 10 | **Outliers in `monthly_charges`** | Low | Range 9.07–58.80. Max is not extreme. No action needed. | No fix needed — distribution is reasonable. |

---

## 4. Feature Engineering Ideas (for later phases)

| New Feature | Derivation | Rationale |
|---|---|---|
| `num_addons` | Count of "Yes" across 6 add-on columns | U-shaped churn relationship — captures engagement level |
| `avg_monthly_charge` | `total_charges / tenure_months` (handle tenure=0) | Normalizes spending by loyalty duration |
| `is_new_customer` | `tenure_months <= 6` | Flags the highest-risk segment (52.6% churn) |
| `has_family` | `partner == 'Yes' OR dependents == 'Yes'` | Combines two strong demographic signals |
| `is_automatic_payment` | `payment_method` in {Credit card, SEPA direct debit} | Groups low-churn payment methods vs. high-churn ones |
| `contract_to_tenure_ratio` | `tenure_months / contract_months` | Measures how much of the contract is fulfilled |
| `has_security_support` | `online_security == 'Yes' OR tech_support == 'Yes'` | Combines the two strongest add-on signals |

---

## 5. Business-First Summary: Actionable Retention Levers

1. **Contract conversion** — Move month-to-month customers (43% churn) to 1–2 year contracts. Offer discounts, device subsidies, or price locks.
2. **Onboarding program** — First 6 months = 52.6% churn. Proactive check-ins, welcome offers, setup assistance.
3. **Fiber quality audit** — Fiber optic churns at 41.9% vs DSL at 18.9%. Investigate network reliability and speed complaints in fiber areas.
4. **Add-on bundling** — Online security + tech support reduce churn by ~27 pp. Create a "Protection Bundle" and offer it at signup or during the first 3 months.
5. **Payment method nudge** — Online bank transfer users churn at 45.3%. Encourage switching to automatic payments (credit card / SEPA direct debit) with a small discount.
6. **Family/household plans** — Customers with dependents churn at only 6.8%. Market family bundles to single/partner-less customers.
7. **Senior support** — Senior citizens churn at 41.1%. Offer simplified plans, dedicated support line, or in-person assistance.
8. **Competitor monitoring** — Top churn reasons are competitor-related (~35%). Consider loyalty discounts for at-risk segments.
