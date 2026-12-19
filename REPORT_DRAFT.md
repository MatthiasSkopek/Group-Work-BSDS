# MegaTelCo customer churn: analysis, prediction model and retention plan

Business Statistics and Data Science, course project WS25/26
Group: _[names]_ · Submission: 12.01.2026 · Status: first draft

> **Summary.** About one in four of MegaTelCo's 4,931 training customers churned (26.5%). The groups most likely to leave are month-to-month customers, new customers in their first year, fiber customers, and customers without dependents. We built a logistic regression that predicts each customer's churn probability. Tested on customers it had not seen, it ranks churners above stayers 86% of the time (ROC-AUC 0.861) and has a log loss of 0.398. A plain guess of 26.5% for everyone would score 0.579. If the company contacts the 20% of customers with the highest predicted risk, it reaches 52% of all churners. Contacting customers at random would reach only 20%. Results on the instructor's holdout data go in Section 5 once they are released.

| Required part (project PDF) | Section |
|---|---|
| 1 Case understanding and problem definition | 1 |
| 2 EDA with plots and interpretations (phases 1 and 2) | 2 |
| 3 Data preparation (phase 3) | 3 |
| 4 Modeling and evaluation, with coefficient interpretation (phases 4 and 5) | 4 |
| 5 Reflection on the holdout evaluation (phase 6) | 5 |
| 6 Business recommendations and deployment plan | 6 |
| Files | `churn_logreg.py`, `jasp_churn_model_data.csv`, JASP file (Appendix A), `predictions/churn_predictions.csv` |

## 1. Case understanding and problem definition

MegaTelCo lost about a quarter of its customers last quarter. The Austrian mobile market is saturated, so every new customer has to be won from a competitor, which is expensive. Keeping an existing customer is cheaper than winning a new one.

The business question is which customers are likely to leave, why they leave, and where the retention budget should go.

Statistically, this is a yes/no outcome: did the customer churn (`churn_value` = 1) or not (0)? Logistic regression is the standard method for this kind of outcome. It gives a churn probability for every customer, and each coefficient says how a characteristic, such as the contract type, changes the odds of churning. We want three things from the model:

1. It should put risky customers at the top of the list, so the company knows whom to call first. ROC-AUC measures this.
2. Its probabilities should be realistic. If it says 30%, about 30 in 100 such customers should actually leave. Log loss measures this, and it is also the main criterion for the holdout data.
3. Management should be able to read it. We prefer a model with readable coefficients over a more complex method that cannot explain its predictions.

The instructor scores the final model on a separate holdout dataset we never see. A model that fits the training data too closely would do worse there. For that reason we judged every model on customers it was not fitted on (cross-validation, Section 4.1).

## 2. Exploratory data analysis

### 2.1 Phase 1: first look at the data

| Check | Result |
|---|---|
| Size | 4,931 customers (rows) and 26 variables (columns). No duplicate customers |
| Numeric variables | `tenure_months` (0 to 72), `monthly_charges` (€9.07 to €58.80, mean €32.17), `total_charges` (€9.34 to €4,314.61), `cltv`, `churn_value` |
| Categorical variables | 20 text variables: demographics, services, contract, billing, payment method, region |
| Missing values | `total_charges` is missing for 11 customers (0.2%), all with tenure 0. `churn_reason` is only filled in for churners |
| Constant variable | `country` is always "Austria" |
| Churn split | 73.5% stayed, 26.5% churned |

Because only about a quarter of customers churn, we split the data so that every test group has the same 26.5% churn share (stratified cross-validation). We also avoid relying on accuracy alone (see Figure 1).

![Churn distribution](plots/V1_churn_distribution.png)
*Figure 1. One customer in four churns. A model that always predicts "no churn" would be 73.5% accurate and still useless, so accuracy alone says little here.*

![Tenure distribution](plots/V2_tenure_distribution.png)
*Figure 2. Tenure has two peaks: many brand-new customers and a large loyal group at 72 months. Churners are concentrated in the first months.*

![Churn by contract](plots/V3_churn_by_contract.png)
*Figure 3. Churn is 43.0% for month-to-month customers, 10.4% for one-year contracts and 2.9% for two-year contracts. Contract type is the strongest single variable.*

**First observations.** Contract type has the biggest effect: month-to-month customers churn about 15 times as often as two-year customers. Churn drops sharply with tenure, and most of it happens in the first year. Four variables need care before modelling. `churn_reason` is only known after a customer has left. `country` has the same value for everyone. `total_charges` has 11 gaps. `cltv` is a company score whose formula we do not know. Questions for the deeper analysis: is the high churn among fiber customers about the product or about its price? Do add-on services keep customers, or do loyal customers simply buy more add-ons?

### 2.2 Phase 2: what is related to churn

![Churn by tenure band](plots/P1_churn_by_tenure_band.png)
*Figure 4. Churn falls from 52.6% in the first 6 months to 9.4% after 4 years. It drops fast at first and then levels off, so we use the logarithm of tenure in the model (Section 3). Business lever: support new customers during their first 6 to 12 months.*

![Churn by internet service](plots/P2_churn_by_internet.png)
*Figure 5. Fiber customers churn at 41.9%, DSL customers at 18.9%, customers without internet at 7.6%. Fiber is the premium product, yet it loses the most customers. Business lever: compare fiber quality and prices with competitors, because competitor offers are the most common churn reason (Figure 10).*

![Churn by payment method](plots/P3_churn_by_payment.png)
*Figure 6. Customers paying by online bank transfer churn at 45.3%, customers paying by automatic credit card at 15.4%. Part of this gap comes from contract type: 79% of online-transfer payers are on month-to-month contracts, against 35% of credit-card payers. After controlling for contract and the other variables, the effect is smaller but still there (odds ratio 1.34, Section 4.3). Business lever: a small discount for switching to automatic payment.*

![Add-ons](plots/P4_churn_by_addons.png)
*Figure 7. Customers with online security or tech support churn at about 15%, customers without at about 42%. Streaming add-ons make almost no difference. Business lever: include security and support in the package for new customers.*

![Monthly charges](plots/P5_monthly_charges_vs_churn.png)
*Figure 8. Churners pay more per month on average, but churn does not rise steadily with price. The monthly charge is almost completely determined by which services a customer has (Section 3.2), so this data cannot separate the effect of price from the effect of the product.*

![Contract × internet heatmap](plots/P6_heatmap_contract_internet.png)
*Figure 9. Month-to-month customers with fiber churn at 54.8%, the worst combination. Of the 987 customers with the highest predicted risk (top 20%), 99.9% are month-to-month and 84% have fiber.*

![Top churn reasons](plots/P8_top_churn_reasons.png)
*Figure 10. Reasons given by customers who left. We use this only for description and never as a model input. Competitor offers and faster competitor speeds come first, followed by the attitude of support staff. The company can act on both price and service.*

### 2.3 Data problems and how we handled them

| Problem | What we found | What we did |
|---|---|---|
| `churn_reason` gives away the answer | Only filled in when the customer churned | Left out of all models |
| `cltv` may give away the answer | Calculated with a company formula we cannot see. Correlated with tenure (r = 0.40) | Left out of the model. As a check we added it back: the AUC did not change at all (Section 4.2), so nothing is lost. We use it only to rank customers by value (Section 6) |
| `churn_label` repeats the target | Identical to `churn_value` | Removed |
| `country` and `customerid` | Same value for everyone / a unique ID | Removed from the model (ID kept for the prediction file) |
| Missing `total_charges` | 11 customers, all with tenure 0 | No filling-in needed, because we drop the variable (next row) |
| `total_charges` repeats other variables | Almost exactly tenure × monthly charge (median ratio 1.000), correlation 0.83 with tenure | Removed: it adds no new information and makes the coefficients unstable |
| "No internet service" as an answer | Six add-on variables have "No internet service" as a third answer, which repeats `internet_service = No` | Add-ons coded as 1 = Yes and 0 = No or no internet. Same for `multiple_lines` ("No phone service") |
| Outliers | Charges between €9 and €59, tenure between 0 and 72. Nothing implausible | Nothing to do |

## 3. Data preparation

### 3.1 Steps

1. Removed `customerid` (kept only as an ID), `country`, `churn_label`, `churn_reason`, `total_charges` and `cltv`.
2. Coded the yes/no variables as 1 = Yes and 0 = No: `senior_citizen`, `partner`, `dependents`, `paperless_billing`, `phone_service`, `multiple_lines`, the six add-ons, and `gender` (1 = male).
3. Turned the three variables with more than two categories into dummy variables. Each is compared with a reference category, the first one alphabetically. JASP uses the same default, so JASP and Python give identical coefficients:
   - `contract`: reference *Month-to-month*; dummies for One year and Two year
   - `internet_service`: reference *DSL*; dummies for Fiber optic and No
   - `payment_method`: reference *Credit card (automatic)*; dummies for Invoice by mail, Online bank transfer and SEPA direct debit
4. Replaced tenure with `log_tenure = ln(1 + tenure_months)`. Churn drops quickly in the first months and then flattens (Figure 4), and the logarithm follows that shape. It improves log loss from 0.407 to 0.399 without adding a variable.
5. For the cross-validation runs in Python, variables are standardised for numerical stability. The coefficients we report come from the unstandardised model, so they are in the original units.

### 3.2 Which variables we kept and why

**Monthly charges removed.** The services a customer has explain 99.9% of the variation in monthly charges (R² = 0.999). With both in the model, the coefficients become unstable. The variance inflation factor (VIF) for monthly charges was 848, and values above 10 are usually treated as a problem. The fiber coefficient turned non-significant (p = 0.38, CI 0.35 to 15.3), which makes no sense given Figure 5. Without monthly charges the predictions are just as good (AUC 0.8606 against 0.8605), and every VIF is 2.7 or lower. This changes how the results should be read: a service's coefficient also contains the price of that service.

**Region removed.** Churn ranges from 21.5% to 31.3% across the nine federal states, and some states have few customers. Adding region made the predictions on unseen customers slightly worse (log loss 0.3996 against 0.3984). That usually means the model is picking up noise.

**Everything else kept**, including weak variables such as gender and senior citizen. With almost 5,000 customers, 21 variables do no harm. The model does about as well on unseen customers as on the training data (AUC 0.861 against 0.864).

### 3.3 Final dataset for the model

4,931 customers, 21 explanatory variables plus the target, no missing values. That is one numeric variable (`log_tenure`), 13 yes/no variables, and 7 dummies from the 3 categorical variables. The target `churn_value` is 1 for 26.5% of customers.

## 4. Modeling and evaluation

### 4.1 How we tested the models

We used 10-fold cross-validation. The data is split into 10 equal parts. The model is fitted on 9 parts and tested on the remaining one, and this is repeated until every part has been the test part once. We repeated the whole procedure 5 times with different splits (50 fits in total, random seed 42) and report the average and standard deviation. Every customer is predicted by a model that did not see them during fitting, which is what will happen with the holdout data.

The metrics we report:

- **ROC-AUC**: how well the model ranks churners above stayers. 0.5 is random guessing and 1.0 is perfect.
- **Log loss**: how realistic the probabilities are. Lower is better. Confident wrong predictions are punished heavily.
- **F1**: a balance between precision (how many flagged customers really churn) and recall (how many churners get flagged), at a chosen cut-off.
- **Accuracy**: share of correct yes/no predictions.

### 4.2 Comparing models

| Model | Variables | ROC-AUC | Log loss | F1 (cut-off 0.5) | Accuracy |
|---|---|---|---|---|---|
| A: core variables only (contract, tenure, charges, internet, payment, paperless) | 10 | 0.836 | 0.427 | 0.566 | 0.792 |
| B: all variables, tenure in months, with monthly charges | 22 | 0.854 | 0.407 | 0.603 | 0.805 |
| C: as B, with log tenure | 22 | 0.861 | 0.399 | 0.606 | 0.808 |
| **D: final model (C without monthly charges)** | **21** | **0.861** | **0.398** | **0.606** | **0.809** |
| E: D plus region | 29 | 0.859 | 0.400 | 0.606 | 0.808 |
| F: D plus cltv | 22 | 0.861 | 0.399 | 0.609 | 0.810 |
| Random forest, same variables as D | 21 | 0.857 | 0.409 | 0.570 | 0.807 |

Standard deviations across the 50 test runs are about 0.015 for AUC and 0.019 for log loss, so differences in the third decimal mean nothing. All results are in `results/cv_model_comparison.csv`.

We chose model D. It predicts as well as any other model, its coefficients are stable, and it is easy to explain. Adding variables (E, F) does not help. As an optional comparison (phase 5) we also tried a random forest, a more flexible method. It did slightly worse on every metric, and it fits the training data much better than new data (AUC 0.881 against 0.857), a sign of overfitting. A version of D with a penalty on large coefficients (ridge) gave the same results as D, which confirms that D does not overfit.

### 4.3 Coefficients of the final model

Fitted on all 4,931 customers. McFadden pseudo-R² = 0.319, AIC = 3930.3. The full table is in `results/coefficients_final_model.csv`.

| Variable (compared with) | β | SE | p | Odds ratio [95% CI] |
|---|---|---|---|---|
| Two-year contract (vs month-to-month) | −1.808 | 0.205 | <.001 | 0.16 [0.11, 0.24] |
| One-year contract (vs month-to-month) | −0.849 | 0.132 | <.001 | 0.43 [0.33, 0.55] |
| log(1 + tenure) | −0.747 | 0.050 | <.001 | 0.47 [0.43, 0.52] |
| Has dependents | −1.426 | 0.141 | <.001 | 0.24 [0.18, 0.32] |
| Fiber internet (vs DSL) | 0.904 | 0.114 | <.001 | 2.47 [1.97, 3.09] |
| No internet (vs DSL) | −0.718 | 0.169 | <.001 | 0.49 [0.35, 0.68] |
| Online security | −0.269 | 0.104 | .010 | 0.76 [0.62, 0.94] |
| Tech support | −0.253 | 0.104 | .015 | 0.78 [0.63, 0.95] |
| Online bank transfer (vs credit card) | 0.294 | 0.120 | .014 | 1.34 [1.06, 1.70] |
| Multiple lines | 0.428 | 0.097 | <.001 | 1.53 [1.27, 1.86] |
| Streaming TV / streaming movies | 0.369 / 0.285 | 0.098 | <.01 | 1.45 / 1.33 |
| Paperless billing | 0.232 | 0.092 | .012 | 1.26 [1.05, 1.51] |
| Phone service | −0.583 | 0.161 | <.001 | 0.56 [0.41, 0.76] |
| Has partner | 0.245 | 0.091 | .007 | 1.28 [1.07, 1.53] |
| Senior, gender, online backup, device protection, invoice by mail, SEPA | | | > .10 | CI includes 1 |

An odds ratio below 1 means lower churn odds, above 1 means higher, and exactly 1 means no effect.

![Odds ratios](plots/M3_odds_ratios.png)
*Figure 11. Odds ratios with 95% confidence intervals, on a log scale. Long contracts, longer tenure and having dependents lower churn. Fiber raises it.*

To make the odds ratios easier to read, we use one example customer: 3 months with the company, month-to-month contract, fiber, pays by online bank transfer, no add-ons. The model gives this customer a 72% churn probability. Each effect below holds the other variables constant.

1. **Contract.** A one-year contract lowers the churn odds by 57% (OR 0.43) and a two-year contract by 84% (OR 0.16). For the example customer, churn falls from 72% to 52% with a one-year contract and to 29% with a two-year contract. Of all the effects, this is the one the company can most easily influence.
2. **Tenure.** Every time (1 + tenure) doubles, the churn odds fall by 40% (2^−0.747 = 0.60). From month 1 to month 12 the odds fall by 75%. The example customer would be at 39% after 24 months instead of 72% at 3 months. Most of the risk is early, so retention money is best spent in the first year.
3. **Fiber.** Fiber customers have 2.5 times the churn odds of otherwise identical DSL customers (72% against 50% for the example customer). Because the service variables also contain price (Section 3.2), we cannot tell whether fiber customers leave because fiber is expensive or because the service disappoints. Network data or competitor prices would be needed to answer that.
4. **Online security and tech support.** Each lowers the odds by about 23%. With both, the example customer drops from 72% to 60%. That is much smaller than the gap in Figure 7 (42% against 15%), because customers who buy add-ons also tend to have longer tenure and longer contracts. Part of the raw difference comes from who buys add-ons. The add-ons themselves explain only some of it.
5. **Dependents.** Customers with dependents have 76% lower odds. The company cannot change this, but it helps with targeting, for example through family plans.

Some results need care. Customers with a partner churn less in the raw data (19.5% against 33.3%), but in the model the odds ratio is 1.28. Partnered customers more often have long contracts, dependents and longer tenure. Once the model accounts for those, the small remaining effect points the other way. This is confounding, and we do not read it as cause and effect. Streaming and multiple lines have odds ratios above 1 partly because they make the bill higher. More generally, this is observational data: the coefficients show associations, and an experiment would be needed to prove that changing something reduces churn.

### 4.4 How well the model classifies

![ROC](plots/M1_roc_curve.png)
*Figure 12. ROC curve for predictions on unseen customers, AUC 0.860. If we pick one churner and one stayer at random, the model gives the churner the higher probability 86% of the time.*

The model's output is a probability. To get a contact list, the company has to choose a cut-off: everyone above it is flagged as at risk.

| Cut-off | Customers flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.25 | 42% | 0.52 | 0.83 | 0.64 |
| **0.35 (best F1)** | **33%** | **0.59** | **0.74** | **0.655** |
| 0.50 | 22% | 0.66 | 0.56 | 0.60 |

![Confusion matrix](plots/M4_confusion_matrix.png)
*Figure 13. Confusion matrix at cut-off 0.35: 967 churners correctly flagged, 342 churners missed, 677 stayers flagged by mistake, 2,945 stayers correctly left alone. At the usual 0.5 cut-off the numbers are 726, 583, 372 and 3,250. With only 26.5% churners, 0.5 is too strict and misses 45% of them.*

Which cut-off to use is a business decision (Section 6.3). A missed churner costs the customer's future revenue, and a wasted contact costs the price of an offer. The first is usually much more expensive, which argues for a cut-off below 0.5.

### 4.5 Can we trust the probabilities? (phase 5)

![Calibration](plots/M2_calibration.png)
*Figure 14. Customers grouped by predicted probability (0 to 0.1, 0.1 to 0.2, and so on). In each group the actual churn rate is within 2 to 3 percentage points of the average prediction. For example, customers predicted at 0.45 churned at 0.45, and customers predicted at 0.75 churned at 0.73. The probabilities can be used directly to estimate expected losses.*

| Predicted range | Customers | Average prediction | Actual churn rate |
|---|---|---|---|
| 0.0 to 0.1 | 2,020 | 0.034 | 0.036 |
| 0.2 to 0.3 | 432 | 0.249 | 0.250 |
| 0.4 to 0.5 | 352 | 0.452 | 0.452 |
| 0.6 to 0.7 | 273 | 0.647 | 0.634 |
| 0.8 to 0.9 | 166 | 0.841 | 0.873 |

## 5. Reflection on the holdout evaluation

### 5.1 Holdout results

_[Fill in after scoring.]_ Running `.venv/bin/python churn_logreg.py <holdout file>` fits model D on all training data and writes `predictions/churn_predictions.csv` with the columns `customer_id, churn_prob`. We submit this file and enter the scores here:

| Metric | Expected (cross-validation) | Holdout | Difference |
|---|---|---|---|
| ROC-AUC | 0.861 ± 0.015 | _[ ]_ | _[ ]_ |
| Log loss | 0.398 ± 0.019 | _[ ]_ | _[ ]_ |

If the holdout customers come from the same population, the scores should land within about 0.03 (AUC) and 0.04 (log loss) of our estimates, which is two standard deviations. Our training and test scores already agree, so a bigger drop would most likely mean the holdout customers differ from the training customers, for example a different customer mix or time period.

### 5.2 What worked well

We kept variables that give away the answer out of the model. `churn_reason` was never used, and `cltv` and `total_charges` were checked before we dropped them, so our test scores should be realistic. We chose the model by its performance on unseen customers and took the simplest one among the best. Ridge and the random forest showed that more complex methods gain nothing here. Removing monthly charges turned unstable coefficients (fiber p = 0.38) into clear ones at no cost. The probabilities match actual churn rates closely, so they can be used for money calculations as they are.

### 5.3 What could be improved

- We did not test interactions such as contract × internet or tenure × contract, although Figure 9 suggests they exist. With more time we would decide on a few in advance and test them the same way.
- The data cannot separate price from product, which weakens the fiber recommendation.
- The data is one snapshot. We predict "has churned", not "will churn in the next three months". A model used in practice needs data recorded before the outcome happened.
- We did not try gradient boosting. Given the random forest result, we would expect a small gain at most.

### 5.4 With more time or resources

We would model the time until churn (survival analysis) instead of a yes/no outcome, add usage, complaint and network-quality data, and run an experiment with a randomly assigned retention offer. That experiment would show which customers can actually be persuaded to stay, which our model cannot tell us.

## 6. Business recommendations and deployment plan

### 6.1 Who is at risk

The 20% of customers with the highest predicted risk (987 customers) churn at 69%, 2.6 times the average. Nearly all of them are on month-to-month contracts (99.9%), most have fiber (84%), most are in their first year (72%), and almost none have dependents (99.6%). Month-to-month fiber customers in their first 12 months form a group of 638 customers with 70% churn.

![Gains](plots/M5_cumulative_gains.png)
*Figure 15. Customers sorted from highest to lowest predicted risk. Contacting the top 10% reaches 29% of all churners, the top 20% reaches 52%, and the top 30% reaches 69%.*

| Share of customers contacted | Share of churners reached | Churn rate in this group | Times the average |
|---|---|---|---|
| 10% | 29% | 77% | 2.9 |
| 20% | 52% | 69% | 2.6 |
| 30% | 69% | 61% | 2.3 |
| 40% | 81% | 54% | 2.0 |

### 6.2 What the company should do

Ranked by the size of the effect in the model and by how easily the company can influence it:

1. **Move customers to longer contracts.** Offer month-to-month customers a 12- or 24-month contract with a price guarantee or a free month (odds ratios 0.43 and 0.16). Target customers with a predicted risk of 0.35 or more who have been with the company at least 3 months.
2. **Look after new customers.** Contact them in months 1, 3 and 6, help with setup, and send a welcome offer. For the example customer, risk falls from 72% at month 3 to 39% at month 24.
3. **Review fiber.** Compare fiber prices with competitors, the most common churn reason, and check network complaints in fiber areas. Offer at-risk fiber customers a speed upgrade or a price match.
4. **Offer a protection bundle.** Give online security and tech support free for the first 6 months, then convert them to paid services (odds ratio about 0.77 each).
5. **Reward automatic payment.** Give €1 to €2 off per month for switching from online bank transfer to SEPA direct debit or credit card (odds ratio 1.34 against credit card).
6. **Spend more on valuable customers.** Rank customers by expected loss, churn probability × CLTV. 414 customers have both a high risk (probability 0.5 or more) and an above-median CLTV. They should get the more expensive offers. High-risk customers with low value get cheaper digital offers.

### 6.3 How many customers to target

Suppose an offer costs *c* and convinces a share *s* of the churners who receive it to stay. Contacting a customer with churn probability *p* is worth it when p × s × CLTV is larger than c. The cut-off should therefore follow from the campaign budget and the offer's success rate. There is nothing special about 0.5.

- Targeting too narrowly (top 10%, cut-off around 0.6): 77% of the contacted customers would have churned, but 71% of all churners are never contacted.
- Targeting too broadly (top 40%, cut-off around 0.3): 81% of churners are reached, but almost half of the contacts go to customers who would have stayed anyway. That wastes money and teaches loyal customers to expect discounts.
- Our proposal: start with the top 20 to 30% (cut-off around 0.35 to 0.45) and adjust once the actual success rate of the offers is known.

### 6.4 Risks

- Some high-risk customers will leave whatever they are offered, and contacting some low-risk customers might remind them to look around. Only a comparison with a randomly chosen control group shows the real effect of a campaign.
- Age and gender should not be used for targeting. They are not significant in the model anyway, and using them would raise fairness concerns.
- Price changes and competitor moves will change the patterns over time. AUC, log loss and the calibration check should be monitored every month and the model refitted every quarter.

### 6.5 Deployment plan

1. Month 0: score all active customers every month with the script and store `churn_prob` and `expected_loss` in the CRM system.
2. Months 1 to 3, pilot: take the top 30% and split them randomly into a group that gets an offer and a control group that is not contacted. Compare churn and return on investment by segment.
3. Month 4 onwards: roll out the measures that worked, with cut-offs based on the measured success rates.
4. Ongoing: monthly monitoring, a refit every quarter, and adding usage and complaint data when available.

## Appendix A: Building the model in JASP (reproduces Section 4.3)

JASP fits the same model as Python. The coefficients should match `results/coefficients_final_model.csv` to three decimals. If they do not, check the reference categories (step 3).

1. Open `jasp_churn_model_data.csv`. The Python script created it: ID and leakage columns are removed, add-ons are recoded to Yes/No, and `log_tenure` is added.
2. Set the variable types. `churn_value` and all Yes/No, contract, internet, payment and gender columns are *Nominal*. `log_tenure` is *Scale*. Do not use `customerid`, `region`, `cltv` or `monthly_charges` (see Section 3.2).
3. Check the reference categories. JASP uses the first category in alphabetical order: Month-to-month, DSL, Credit card (automatic), No and Female. These are the same as in Python. You can check them in the data editor's label view.
4. Go to Regression, then Logistic Regression. Dependent variable: `churn_value`. Covariate: `log_tenure`. Factors: `senior_citizen, partner, dependents, paperless_billing, phone_service, multiple_lines, gender, online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies, contract, internet_service, payment_method`. Method: *Enter*.
5. Under Statistics, tick Estimates, Odds ratios, Confidence intervals (95%, odds-ratio scale) and Multicollinearity diagnostics. Under Performance diagnostics, tick the confusion matrix and the performance metrics (AUC, sensitivity, specificity, precision, F-measure, Brier score).
6. To show the comparisons in JASP, add `monthly_charges` and look at the VIF and the fiber confidence interval. To compare AIC, swap `log_tenure` for `tenure_months`.
7. JASP's standard logistic regression reports results on the training data only and has no cross-validation. The cross-validated numbers in Section 4 come from the Python script. Depending on the version, JASP's Machine Learning module can add a holdout or cross-validation estimate.
8. Save the analysis as `churn_model.jasp` and submit it together with the script.

## Appendix B: Reproducing the results

```bash
cd Statistic
python3 -m venv .venv && .venv/bin/pip install pandas openpyxl scikit-learn statsmodels matplotlib seaborn
.venv/bin/python churn_logreg.py                 # CV table, coefficients, M1–M5 plots, JASP export
.venv/bin/python churn_logreg.py holdout.xlsx    # + predictions/churn_predictions.csv
```

| File | Contents |
|---|---|
| `results/cv_model_comparison.csv` | Table in Section 4.2, including standard deviations, Brier score and max VIF |
| `results/coefficients_final_model.csv` | Table in Section 4.3, including VIF |
| `results/threshold_table.csv`, `calibration_table.csv`, `gains_table.csv` | Sections 4.4 to 6.1 |
| `results/oof_predictions_train.csv` | Each customer's predicted probability from the model that did not see them |
| `plots/M1–M5_*.png` | Model figures. The EDA figures V1 to V3 and P1 to P10 come from `generate_plots.py` |

All random steps use seed 42. Python 3.14, scikit-learn 1.10, statsmodels 0.15.
