"""Paper 1 - Explainable and profit-aware churn prediction (IBM Telco Customer Churn).

Usage:  python run_churn.py --data ../data/WA_Fn-UseC_-Telco-Customer-Churn.csv --out ../results
Outputs: tables (CSV) and figures (PNG) used in the manuscript.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

SEED = 42
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]


def load(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)          # blank = new customers with tenure 0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"}).fillna(df["SeniorCitizen"].astype(str))
    y = (df["Churn"].astype(str).str.strip() == "Yes").astype(int).values
    X = df.drop(columns=["customerID", "Churn"])
    return X, y


def models(cat, num):
    pre_lin = ColumnTransformer([("num", StandardScaler(), num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat)])
    pre_tree = ColumnTransformer([("num", "passthrough", num),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat)])
    return {
        "Logistic regression": Pipeline([("pre", pre_lin), ("m", LogisticRegression(max_iter=2000, C=1.0))]),
        "Random forest": Pipeline([("pre", pre_tree), ("m", RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=SEED))]),
        "Gradient boosting": Pipeline([("pre", pre_tree), ("m", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=SEED))]),
    }


def top_lift(y, p, frac=0.1):
    k = max(1, int(round(frac * len(y))))
    return y[np.argsort(-p)[:k]].mean() / y.mean()


def profit_curve(y, p, clv, cost, accept):
    """Expected campaign profit when targeting the top-k% by predicted risk.
    A targeted churner accepts the offer with probability `accept` and is retained (gain = CLV);
    every targeted customer receives the offer (cost)."""
    order = np.argsort(-p)
    ys, cs = y[order], clv[order]
    gain = np.cumsum(ys * cs * accept) - cost * np.arange(1, len(y) + 1)
    fracs = np.arange(1, len(y) + 1) / len(y)
    return fracs, gain


def main(a):
    os.makedirs(a.out, exist_ok=True)
    X, y = load(a.data)
    cat = [c for c in X.columns if c not in NUM]
    M = models(cat, NUM)
    print(f"n={len(y)}  churn rate={y.mean():.3f}")
    pd.DataFrame({"n": [len(y)], "churn_rate": [y.mean()], "n_features_raw": [X.shape[1]]}).to_csv(
        f"{a.out}/table1_sample.csv", index=False)

    # descriptive churn rates by key categories
    desc = []
    for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "PaperlessBilling", "SeniorCitizen"]:
        g = pd.DataFrame({"v": X[c].values, "y": y}).groupby("v")["y"].agg(["count", "mean"])
        for v, r in g.iterrows():
            desc.append({"variable": c, "level": v, "n": int(r["count"]), "churn_rate": r["mean"]})
    pd.DataFrame(desc).to_csv(f"{a.out}/table2_churn_by_group.csv", index=False)

    # E1: repeated stratified CV
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
    rows, oof = [], {m: np.zeros(len(y)) for m in M}
    for f, (tr, te) in enumerate(cv.split(X, y)):
        for name, pipe in M.items():
            pipe.fit(X.iloc[tr], y[tr])
            p = pipe.predict_proba(X.iloc[te])[:, 1]
            if f < 5:
                oof[name][te] = p                      # out-of-fold predictions from first repeat
            rows.append({"fold": f, "model": name, "roc_auc": roc_auc_score(y[te], p),
                         "pr_auc": average_precision_score(y[te], p), "brier": brier_score_loss(y[te], p),
                         "top10_lift": top_lift(y[te], p)})
    cvres = pd.DataFrame(rows)
    cvres.to_csv(f"{a.out}/cv_folds.csv", index=False)
    summ = cvres.groupby("model").agg(["mean", "std"]).drop(columns="fold")
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(f"{a.out}/table3_performance.csv")
    print(summ.round(3))

    # paired comparison vs logistic regression (fold-wise differences)
    piv = cvres.pivot(index="fold", columns="model", values="roc_auc")
    comp = []
    for m in M:
        if m == "Logistic regression":
            continue
        d = piv[m] - piv["Logistic regression"]
        comp.append({"model": m, "mean_diff_auc": d.mean(), "sd": d.std(), "share_folds_better": (d > 0).mean()})
    pd.DataFrame(comp).to_csv(f"{a.out}/table3b_auc_vs_logit.csv", index=False)

    # E2: calibration (out-of-fold, first repeat)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, p in oof.items():
        fy, fx = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(fx, fy, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Observed churn rate"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig2_calibration.png", dpi=300); plt.close(fig)

    # E3: permutation importance on a held-out test set (by original variable)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    imp_rows = []
    for name, pipe in M.items():
        pipe.fit(Xtr, ytr)
        r = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=a.perm_repeats,
                                   random_state=SEED, n_jobs=-1)
        for c, m_, s_ in zip(X.columns, r.importances_mean, r.importances_std):
            imp_rows.append({"model": name, "variable": c, "auc_drop_mean": m_, "auc_drop_sd": s_})
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(f"{a.out}/table4_permutation_importance.csv", index=False)
    best = summ["roc_auc_mean"].idxmax()
    top = imp[imp.model == best].sort_values("auc_drop_mean", ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top.variable, top.auc_drop_mean, xerr=top.auc_drop_sd, color="#3b6ea5")
    ax.set_xlabel("Fall in test ROC-AUC when shuffled"); fig.tight_layout()
    fig.savefig(f"{a.out}/fig3_importance.png", dpi=300); plt.close(fig)

    # partial dependence-style view: churn risk by tenure band for best model
    pipe = M[best]
    bands = pd.cut(Xte["tenure"], [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    pr = pipe.predict_proba(Xte)[:, 1]
    pd.DataFrame({"tenure_band": bands, "pred": pr, "actual": yte}).groupby("tenure_band", observed=True).mean() \
        .to_csv(f"{a.out}/table5_risk_by_tenure.csv")

    # E4: profit analysis on out-of-fold predictions
    clv = (X["MonthlyCharges"].values * a.horizon_months)
    prof_rows = []
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for accept in a.accept_rates:
        for cost in a.offer_costs:
            for name, p in oof.items():
                fr, g = profit_curve(y, p, clv, cost, accept)
                k = int(np.argmax(g))
                prof_rows.append({"model": name, "accept_rate": accept, "offer_cost": cost,
                                  "best_target_share": fr[k], "max_profit": g[k],
                                  "profit_per_customer": g[k] / len(y),
                                  "profit_at_top10": g[int(0.1 * len(y)) - 1]})
                if accept == a.accept_rates[1] and cost == a.offer_costs[0]:
                    ax.plot(fr * 100, g / 1000, label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Customers targeted (%)"); ax.set_ylabel("Expected campaign profit (thousand $)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{a.out}/fig4_profit.png", dpi=300); plt.close(fig)
    pd.DataFrame(prof_rows).to_csv(f"{a.out}/table6_profit.csv", index=False)

    # ROC-AUC distribution figure
    fig, ax = plt.subplots(figsize=(5, 4))
    cvres.boxplot(column="roc_auc", by="model", ax=ax, grid=False)
    ax.set_title(""); plt.suptitle(""); ax.set_ylabel("ROC-AUC (test folds)"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig1_auc_folds.png", dpi=300); plt.close(fig)

    json.dump(vars(a), open(f"{a.out}/run_config.json", "w"), indent=2)
    print("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--perm_repeats", type=int, default=20)
    ap.add_argument("--horizon_months", type=int, default=12, help="CLV = monthly charge x months")
    ap.add_argument("--accept_rates", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--offer_costs", type=float, nargs="+", default=[20.0, 50.0])
    main(ap.parse_args())
