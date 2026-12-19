"""MegaTelCo churn - logistic regression baseline (Phases 3-6).

Usage (from the Statistic folder):
    .venv/bin/python churn_logreg.py                      # CV, model, plots, JASP export
    .venv/bin/python churn_logreg.py holdout.xlsx         # + writes predictions/churn_predictions.csv

Everything is seeded, so reruns reproduce the numbers in REPORT_DRAFT.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

HERE = Path(__file__).parent
TRAIN = HERE / "bsds_telco_customer_churn_train.xlsx"
PLOTS, RESULTS, PRED = HERE / "plots", HERE / "results", HERE / "predictions"
SEED = 42
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"

ADDONS = ["online_security", "online_backup", "device_protection",
          "tech_support", "streaming_tv", "streaming_movies"]
YESNO = ["senior_citizen", "partner", "dependents", "paperless_billing",
         "phone_service", "multiple_lines"] + ADDONS
# First level = reference category. Alphabetical order, which is also what JASP uses by default.
LEVELS = {
    "contract": ["Month-to-month", "One year", "Two year"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "payment_method": ["Credit card (automatic)", "Invoice by mail",
                       "Online bank transfer", "SEPA direct debit (automatic)"],
    "region": ["Vienna", "Burgenland", "Carinthia", "Lower Austria", "Salzburg",
               "Styria", "Tyrol", "Upper Austria", "Vorarlberg"],
}


def load(path):
    path = Path(path)
    return pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)


def prepare(df):
    """Raw frame -> numeric design matrix. Same columns for train and holdout."""
    X = pd.DataFrame(index=df.index)
    # "No internet service" / "No phone service" -> 0; that info already lives in
    # internet_service / phone_service, and keeping it as a level would be perfectly collinear.
    for c in YESNO:
        X[c] = (df[c] == "Yes").astype(int)
    X["gender_male"] = (df["gender"] == "Male").astype(int)
    X["tenure_months"] = df["tenure_months"]
    X["log_tenure"] = np.log1p(df["tenure_months"])
    X["monthly_charges"] = df["monthly_charges"]
    X["cltv_k"] = df["cltv"] / 1000
    for c, levels in LEVELS.items():
        unknown = set(df[c].dropna()) - set(levels)
        assert not unknown, f"unseen levels in {c}: {unknown}"
        for lvl in levels[1:]:
            X[f"{c}={lvl}"] = (df[c] == lvl).astype(int)
    assert X.notna().all().all(), "missing values in model features"
    return X


def dummies(var):
    return [f"{var}={lvl}" for lvl in LEVELS[var][1:]]


BASE = (["senior_citizen", "partner", "dependents", "paperless_billing", "phone_service",
         "multiple_lines", "gender_male"] + ADDONS
        + dummies("contract") + dummies("internet_service") + dummies("payment_method"))
# monthly_charges is ~deterministic in the booked services (R2 = 0.999, VIF > 800), so the
# final model drops it: same CV performance, interpretable service coefficients.
SPECS = {
    "A_core": ["tenure_months", "monthly_charges", "paperless_billing"]
              + dummies("contract") + dummies("internet_service") + dummies("payment_method"),
    "B_all_linear_tenure": BASE + ["monthly_charges", "tenure_months"],
    "C_all_log_tenure": BASE + ["monthly_charges", "log_tenure"],
    "D_final_no_monthly": BASE + ["log_tenure"],
    "E_D+region": BASE + ["log_tenure"] + dummies("region"),
    "F_D+cltv": BASE + ["log_tenure", "cltv_k"],
}
FINAL = "D_final_no_monthly"  # chosen from the CV table; see report section 4.2


def logreg(C=1e4):
    # C=1e4 on standardised inputs ~ the unpenalised MLE that JASP/statsmodels fit
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def cv_table(X, y):
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "log_loss": "neg_log_loss",
               "brier": "neg_brier_score", "f1@0.5": "f1", "accuracy": "accuracy"}
    models = {name: (logreg(), cols) for name, cols in SPECS.items()}
    models["D_ridge_C=0.1"] = (logreg(C=0.1), SPECS[FINAL])
    models["RandomForest"] = (RandomForestClassifier(n_estimators=500, min_samples_leaf=20,
                                                     random_state=SEED, n_jobs=-1), SPECS[FINAL])
    rows = []
    for name, (model, cols) in models.items():
        r = cross_validate(model, X[cols], y, cv=cv, scoring=scoring, return_train_score=True)
        row = {"model": name, "n_features": len(cols)}
        for k in scoring:
            sign = -1 if k in ("log_loss", "brier") else 1
            row[k] = sign * r[f"test_{k}"].mean()
            row[f"{k}_sd"] = r[f"test_{k}"].std()
        row["train_auc"] = r["train_roc_auc"].mean()
        Xc = X[cols].astype(float).values
        row["max_VIF"] = max(variance_inflation_factor(Xc, i) for i in range(len(cols)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def fit_statsmodels(X, y, cols):
    res = sm.Logit(y, sm.add_constant(X[cols].astype(float))).fit(disp=0)
    ci = res.conf_int()
    coef = pd.DataFrame({"beta": res.params, "se": res.bse, "z": res.tvalues, "p": res.pvalues,
                         "odds_ratio": np.exp(res.params),
                         "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1])})
    vif = pd.Series([variance_inflation_factor(X[cols].astype(float).values, i)
                     for i in range(len(cols))], index=cols, name="VIF")
    return res, coef.join(vif)


def threshold_report(y, p):
    rows = []
    for t in np.round(np.arange(0.10, 0.71, 0.05), 2):
        pred = (p >= t).astype(int)
        rows.append({"threshold": t, "f1": f1_score(y, pred), "precision": precision_score(y, pred),
                     "recall": recall_score(y, pred), "share_flagged": pred.mean()})
    return pd.DataFrame(rows).set_index("threshold")


def calibration_table(y, p):
    bins = pd.cut(p, np.arange(0, 1.01, 0.1), include_lowest=True)
    return (pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin", observed=True)
            .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")))


def gains_table(y, p):
    order = np.argsort(-p)
    ys = np.asarray(y)[order]
    rows = []
    for share in (0.1, 0.2, 0.3, 0.4, 0.5):
        k = int(round(share * len(ys)))
        rows.append({"top_share_contacted": share, "churners_captured": ys[:k].sum() / ys.sum(),
                     "churn_rate_in_group": ys[:k].mean(), "lift": ys[:k].mean() / ys.mean()})
    return pd.DataFrame(rows).set_index("top_share_contacted")


def plots(y, p, coef, thr):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "axes.grid": True, "grid.color": "#e6e6e6"})
    # M1 ROC
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"Logistic regression (AUC = {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Random (AUC = 0.5)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
           title="ROC curve, out-of-fold predictions (10-fold CV)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(PLOTS / "M1_roc_curve.png", dpi=150); plt.close(fig)

    # M2 calibration
    cal = calibration_table(y, p)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Perfect calibration")
    ax.plot(cal.mean_predicted, cal.observed_rate, color=BLUE, lw=2, marker="o", ms=8,
            label="Model (bins of 0.1)")
    for _, r in cal.iterrows():
        ax.annotate(f"n={int(r.n)}", (r.mean_predicted, r.observed_rate), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color=GREY)
    ax.set(xlabel="Mean predicted churn probability", ylabel="Observed churn rate",
           title="Calibration: predicted vs observed churn", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(PLOTS / "M2_calibration.png", dpi=150); plt.close(fig)

    # M3 odds-ratio forest plot
    c = coef.drop("const").sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = [GREY if lo < 1 < hi else ORANGE if o > 1 else BLUE
              for o, lo, hi in zip(c.odds_ratio, c.or_ci_low, c.or_ci_high)]
    ax.errorbar(c.odds_ratio, range(len(c)), xerr=[c.odds_ratio - c.or_ci_low, c.or_ci_high - c.odds_ratio],
                fmt="none", ecolor=GREY, elinewidth=1, capsize=0)
    ax.scatter(c.odds_ratio, range(len(c)), c=colors, s=40, zorder=3)
    ax.axvline(1, color=GREY, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yticks(range(len(c)), c.index)
    ax.set_xlabel("Odds ratio (log scale), 95% CI")
    ax.set_title("Odds ratios, final model\norange = raises churn, blue = lowers, grey = CI includes 1", loc="right")
    fig.tight_layout(); fig.savefig(PLOTS / "M3_odds_ratios.png", dpi=150); plt.close(fig)

    # M4 confusion matrix at chosen threshold
    cm = confusion_matrix(y, (p >= thr).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n({v / cm.sum():.1%})", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "#191919", fontsize=12)
    ax.set_xticks([0, 1], ["Pred: stay", "Pred: churn"]); ax.set_yticks([0, 1], ["Actual: stay", "Actual: churn"])
    ax.set_title(f"Confusion matrix at threshold {thr:.2f} (OOF)")
    fig.tight_layout(); fig.savefig(PLOTS / "M4_confusion_matrix.png", dpi=150); plt.close(fig)

    # M5 cumulative gains
    ys = np.asarray(y)[np.argsort(-p)]
    share = np.arange(1, len(ys) + 1) / len(ys)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(share, np.cumsum(ys) / ys.sum(), color=BLUE, lw=2, label="Target by model score")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Random targeting")
    ax.set(xlabel="Share of customers contacted (highest risk first)", ylabel="Share of churners reached",
           title="Cumulative gains: who to call first")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(PLOTS / "M5_cumulative_gains.png", dpi=150); plt.close(fig)


def export_jasp(df):
    """Model-ready CSV for JASP: leakage/ID columns dropped, add-ons binarised, log tenure added."""
    out = df.drop(columns=["country", "churn_label", "churn_reason", "total_charges"]).copy()
    for c in ["multiple_lines"] + ADDONS:
        out[c] = np.where(out[c] == "Yes", "Yes", "No")
    out["log_tenure"] = np.log1p(out["tenure_months"])
    out.to_csv(HERE / "jasp_churn_model_data.csv", index=False)


def predict_holdout(train_df, X, y, path):
    hold = load(path)
    model = logreg().fit(X[SPECS[FINAL]], y)
    p = model.predict_proba(prepare(hold)[SPECS[FINAL]])[:, 1]
    id_col = "customer_id" if "customer_id" in hold else "customerid"
    PRED.mkdir(exist_ok=True)
    out = pd.DataFrame({"customer_id": hold[id_col], "churn_prob": p})
    out.to_csv(PRED / "churn_predictions.csv", index=False)
    print(f"\nWrote {len(out)} predictions to {PRED / 'churn_predictions.csv'}")
    if "churn_value" in hold:  # only if labels are released
        print(f"Holdout ROC-AUC {roc_auc_score(hold.churn_value, p):.4f} | "
              f"log loss {log_loss(hold.churn_value, p):.4f}")


def main():
    PLOTS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    df = load(TRAIN)
    X, y = prepare(df), df["churn_value"]
    print(f"Modelling data: {X.shape[0]} rows, {len(SPECS[FINAL])} features (final spec), churn rate {y.mean():.3f}")

    cv = cv_table(X, y)
    cv.to_csv(RESULTS / "cv_model_comparison.csv")
    print("\n=== 10-fold x5 repeated stratified CV ===")
    print(cv[["n_features", "roc_auc", "roc_auc_sd", "log_loss", "log_loss_sd", "brier", "f1@0.5",
              "accuracy", "train_auc", "max_VIF"]].round(4).to_string())

    res, coef = fit_statsmodels(X, y, SPECS[FINAL])
    coef.to_csv(RESULTS / "coefficients_final_model.csv")
    print(f"\n=== Final model ({FINAL}), fit on all training data ===")
    print(f"McFadden pseudo-R2 {res.prsquared:.3f} | AIC {res.aic:.1f} | LL {res.llf:.1f} | n {int(res.nobs)}")
    print(coef.round(4).to_string())

    p = cross_val_predict(logreg(), X[SPECS[FINAL]], y, method="predict_proba",
                          cv=StratifiedKFold(10, shuffle=True, random_state=SEED))[:, 1]
    pd.DataFrame({"customer_id": df.customerid, "churn_value": y, "oof_prob": p}).to_csv(
        RESULTS / "oof_predictions_train.csv", index=False)
    print(f"\nOOF: AUC {roc_auc_score(y, p):.4f} | log loss {log_loss(y, p):.4f} | "
          f"Brier {brier_score_loss(y, p):.4f} | baseline log loss (predict {y.mean():.3f}) "
          f"{log_loss(y, np.full(len(y), y.mean())):.4f}")

    thr_tab = threshold_report(y, p)
    thr = float(thr_tab.f1.idxmax())
    thr_tab.to_csv(RESULTS / "threshold_table.csv")
    print("\n=== Threshold table (OOF) ===\n" + thr_tab.round(3).to_string())
    for t in (0.5, thr):
        tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int)).ravel()
        print(f"threshold {t:.2f}: TN {tn} FP {fp} FN {fn} TP {tp}")

    cal, gains = calibration_table(y, p), gains_table(y, p)
    cal.to_csv(RESULTS / "calibration_table.csv"); gains.to_csv(RESULTS / "gains_table.csv")
    print("\n=== Calibration (OOF) ===\n" + cal.round(3).to_string())
    print("\n=== Gains (OOF) ===\n" + gains.round(3).to_string())

    plots(y, p, coef, thr)
    export_jasp(df)

    if len(sys.argv) > 1:
        predict_holdout(df, X, y, sys.argv[1])


if __name__ == "__main__":
    main()
