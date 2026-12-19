# Churn logistic regression in jamovi

This guide rebuilds the final model from the report (Section 4.3, model D) in jamovi. It uses the cleaned dataset `jasp_churn_model_data.csv`, the same file as the JASP workflow. The name says JASP, but it is a plain CSV that jamovi opens without changes.

If you follow the steps, jamovi gives the same coefficients as Python and JASP. The "What you should see" boxes list the numbers to check against. They were checked with the analysis engine of jamovi 2.7.39 (`jmv::logRegBin`), which matched the Python results to every reported decimal.

## What is in the cleaned file

4,931 customers and 23 columns. The Python script (`churn_logreg.py`) has already:

- removed `country`, `churn_label`, `churn_reason` and `total_charges`
- recoded the six add-ons and `multiple_lines` to Yes/No ("No internet service" and "No phone service" count as No)
- added `log_tenure = ln(1 + tenure_months)`

The file still has `customerid`, `region`, `cltv` and `monthly_charges`. They are not used in the final model, but you need them for the comparisons in step 6.

## 1. Open the data

**Shortcut:** open `churn_cleaned.omv` instead of the CSV. It has the same data with all variable types already set: `churn_value` is Nominal, `customerid` is an ID, and every factor lists its reference category first, so the defaults in step 3 are already right. Notes on the unused variables are stored as variable descriptions. With this file you can skip the rest of step 1.

1. In jamovi, open the menu (☰), then Open, then Browse, and select `jasp_churn_model_data.csv`.
2. Go to the Data tab and click Setup to check the variable types:

| Variable | Measure type |
|---|---|
| `churn_value` | **Nominal** (jamovi imports it as Continuous because it is 0/1, so change it) |
| `tenure_months`, `log_tenure`, `monthly_charges`, `cltv` | Continuous |
| All other columns (Yes/No variables, `gender`, `contract`, `internet_service`, `payment_method`, `region`) | Nominal |
| `customerid` | ID (or leave it as Nominal and do not use it) |

## 2. Descriptives (optional, for Section 2 of the report)

- Exploration, then Descriptives: `tenure_months` and `monthly_charges`, split by `churn_value`. Tick histograms or box plots.
- Frequencies, then Contingency Tables (Independent Samples): rows `contract`, columns `churn_value`, with row percentages ticked. This gives the churn rate per contract type: month-to-month 43.0%, one year 10.4%, two year 2.9%. The same works for `internet_service`, `payment_method` and the add-ons. The χ² test underneath shows whether the difference is significant.

## 3. Set up the logistic regression

Go to Analyses, then Regression, then **2 Outcomes (Binomial)**.

- Dependent Variable: `churn_value`
- Covariates: `log_tenure`
- Factors: `senior_citizen`, `partner`, `dependents`, `paperless_billing`, `phone_service`, `multiple_lines`, `gender`, `online_security`, `online_backup`, `device_protection`, `tech_support`, `streaming_tv`, `streaming_movies`, `contract`, `internet_service`, `payment_method`

Leave out `monthly_charges` (it is almost fully determined by the services, see report Section 3.2), `region`, `cltv`, `tenure_months` and `customerid`.

**Model Builder:** all variables stay in Block 1 (the default).

**Reference Levels:** set these explicitly. Each coefficient is then a comparison with this category, and the results match the report.

| Variable | Reference level |
|---|---|
| `churn_value` | 0 (so jamovi models the probability of churn = 1) |
| `contract` | Month-to-month |
| `internet_service` | DSL |
| `payment_method` | Credit card (automatic) |
| `gender` | Female |
| All Yes/No variables | No |

## 4. Choose the output

| Panel | Tick |
|---|---|
| Model Fit | Deviance, AIC, BIC, Overall model test, Pseudo R²: McFadden's R² |
| Model Coefficients | Omnibus test (likelihood ratio tests), Estimate with Confidence interval, Odds ratio with Confidence interval |
| Assumption Checks | Collinearity statistics |
| Estimated Marginal Means | Add `contract` (and `internet_service`) as terms, tick the marginal means plot. This shows the predicted churn probability per contract type, which is easy to show in the report |
| Prediction | Cut-off 0.35 (see report Section 4.4). Classification table, Accuracy, Specificity, Sensitivity, AUC, ROC curve. The Cut-off plot is optional |

> **What you should see**
>
> - Model fit: deviance 3886.3, AIC 3930.3, BIC 4073.4, McFadden R² 0.319. Overall model test χ² = 1820.8 with df = 21, p < .001
> - Coefficients: the same as the table in report Section 4.3. Examples: two-year contract estimate −1.808 (odds ratio 0.16), fiber 0.904 (odds ratio 2.47), log_tenure −0.747 (odds ratio 0.47), dependents −1.426 (odds ratio 0.24)
> - Collinearity: every VIF is 2.7 or lower
> - AUC 0.864
> - Classification table at cut-off 0.35: 970 churners correctly flagged, 339 missed, 677 stayers flagged by mistake, 2,945 stayers correct. Accuracy 0.794, sensitivity 0.741, specificity 0.813
> - At cut-off 0.5: 732 / 577 / 358 / 3,264. Accuracy 0.810, sensitivity 0.559, specificity 0.901
>
> If a coefficient has the right size but the opposite sign, a reference level is set the other way round (step 3).

These AUC and classification numbers are measured on the training data. They are slightly better than the cross-validated numbers in the report (AUC 0.861, and 967 / 342 at cut-off 0.35), because there every customer was predicted by a model that had not seen them. jamovi has no built-in cross-validation for logistic regression, so the report's cross-validated metrics and log loss come from the Python script. The small gap (0.864 against 0.861) is itself worth reporting: it shows the model is not overfitting.

## 5. Reading the output for the report

- **Estimate** is the coefficient β on the log-odds scale. A negative value means lower churn.
- **Odds ratio** = e^β. For example, 0.16 for a two-year contract means its churn odds are 84% lower than for month-to-month, with the other variables held constant.
- **Omnibus (likelihood ratio) tests** give one test per variable. That is useful for variables with several categories, such as `payment_method`: it tests whether payment method matters at all, instead of each category separately.
- **Estimated marginal means** give predicted probabilities per category with the other variables at their average. This is often easier to explain to management than odds ratios.

## 6. Model comparisons (report Sections 3.2 and 4.2)

jamovi can compare nested models with **blocks** in the Model Builder. Add a second block containing the extra variable(s). jamovi then shows a Model Comparisons table with the likelihood ratio test and both AICs.

| Comparison | How | Expected result |
|---|---|---|
| Does region help? | Block 2: add `region` (set any reference level, e.g. Vienna) | χ² = 7.11, df = 8, p = 0.52. AIC rises from 3930.3 to 3939.2. Region adds nothing |
| Monthly charges and collinearity | Add `monthly_charges` to the model (Block 1 or 2) and look at the collinearity statistics | VIF for monthly charges around 850, and the fiber coefficient becomes non-significant with a huge confidence interval. AIC 3932.3 (worse) |
| Log tenure or tenure in months? | Replace `log_tenure` with `tenure_months` (not a nested comparison, so compare AIC by hand) | AIC 4016.8 against 3930.3 for log tenure. The log version fits much better |

## 7. Predictions for the holdout file (optional)

The project needs a CSV with `customer_id, churn_prob` for the holdout customers. The simplest way is the Python script (`.venv/bin/python churn_logreg.py <holdout file>`). jamovi can do it too, by typing in the model as a formula:

1. Open the holdout file in jamovi. It can be the raw holdout file: the formula below handles "No internet service" and "No phone service" itself.
2. Data tab, then Compute. Name the new variable `churn_prob` and paste this formula:

```
1 / (1 + EXP(-(1.107113
  +0.050223 * IF(senior_citizen == "Yes", 1, 0)
  +0.244680 * IF(partner == "Yes", 1, 0)
  -1.425594 * IF(dependents == "Yes", 1, 0)
  +0.231963 * IF(paperless_billing == "Yes", 1, 0)
  -0.583428 * IF(phone_service == "Yes", 1, 0)
  +0.428151 * IF(multiple_lines == "Yes", 1, 0)
  -0.101348 * IF(gender == "Male", 1, 0)
  -0.269133 * IF(online_security == "Yes", 1, 0)
  -0.078546 * IF(online_backup == "Yes", 1, 0)
  +0.157107 * IF(device_protection == "Yes", 1, 0)
  -0.253142 * IF(tech_support == "Yes", 1, 0)
  +0.369315 * IF(streaming_tv == "Yes", 1, 0)
  +0.284543 * IF(streaming_movies == "Yes", 1, 0)
  -0.849418 * IF(contract == "One year", 1, 0)
  -1.807992 * IF(contract == "Two year", 1, 0)
  +0.904170 * IF(internet_service == "Fiber optic", 1, 0)
  -0.717880 * IF(internet_service == "No", 1, 0)
  +0.005674 * IF(payment_method == "Invoice by mail", 1, 0)
  +0.293957 * IF(payment_method == "Online bank transfer", 1, 0)
  +0.031112 * IF(payment_method == "SEPA direct debit (automatic)", 1, 0)
  -0.746518 * LN(1 + tenure_months))))
```

3. Check: in the training file, customer `3668-QPYBK` should get 0.3757. The formula reproduces the fitted model to six decimals.
4. Export the data (☰, Export, CSV). In Excel or similar, keep only `customerid` and `churn_prob` and rename `customerid` to `customer_id`.

The coefficients come from `results/coefficients_final_model.csv`. If the model is ever refitted, the formula has to be updated with the new values.

## 8. Saving

Save the analysis as a `.omv` file. It stores the data, all analysis settings and the output, so another group member can open it and see exactly what was done. Submit it together with the Python script.
