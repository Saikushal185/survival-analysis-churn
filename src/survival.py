"""Survival analysis of subscription churn — from scratch.

Three classic tools, no `lifelines` required:

  * Kaplan-Meier  — non-parametric survival curve S(t), per contract group
  * log-rank test — is the difference between the two curves significant?
  * Cox PH        — semi-parametric hazard model fit by maximizing the Breslow
                    partial likelihood (scipy optimizer), giving hazard ratios

Right-censoring is handled throughout (active subscriptions contribute
risk-set information without an event).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "subscriptions.csv"
REPORTS = ROOT / "reports"


def kaplan_meier(time, event):
    order = np.argsort(time)
    time, event = time[order], event[order]
    uniq = np.unique(time[event == 1])
    surv, t_pts = [], []
    s = 1.0
    n = len(time)
    for t in uniq:
        at_risk = (time >= t).sum()
        d = ((time == t) & (event == 1)).sum()
        s *= (1 - d / at_risk)
        t_pts.append(t)
        surv.append(s)
    return np.array(t_pts), np.array(surv)


def logrank(time, event, group):
    """Two-group log-rank test statistic and p-value."""
    times = np.unique(time[event == 1])
    O1 = E1 = V = 0.0
    g1 = group == 1
    for t in times:
        at_risk = time >= t
        n = at_risk.sum()
        n1 = (at_risk & g1).sum()
        d = ((time == t) & (event == 1)).sum()
        d1 = ((time == t) & (event == 1) & g1).sum()
        O1 += d1
        E1 += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = (O1 - E1) ** 2 / V
    p = stats.chi2.sf(chi2, df=1)
    return float(chi2), float(p)


def cox_ph(X, time, event):
    """Fit Cox PH via Breslow partial-likelihood maximization."""
    order = np.argsort(-time)  # descending so cumulative sum = risk set
    X, time, event = X[order], time[order], event[order]

    def neg_log_pl(beta):
        eta = X @ beta
        exp_eta = np.exp(eta)
        risk_cumsum = np.cumsum(exp_eta)  # sum over risk set (time >= t_i)
        ll = np.sum((eta - np.log(risk_cumsum))[event == 1])
        return -ll

    res = minimize(neg_log_pl, np.zeros(X.shape[1]), method="BFGS")
    beta = res.x
    # standard errors from the inverse Hessian
    se = np.sqrt(np.diag(res.hess_inv))
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    return beta, se, z, p


def main():
    df = pd.read_csv(DATA)
    time = df["duration"].to_numpy()
    event = df["event"].to_numpy()

    print(f"{len(df):,} subscriptions, {event.mean()*100:.1f}% churned\n")

    # Kaplan-Meier per contract group + log-rank
    group = (df["contract"] == "month_to_month").astype(int).to_numpy()
    chi2, p = logrank(time, event, group)
    print(f"Log-rank (month-to-month vs annual): chi2={chi2:.1f}, p={p:.2e}")

    # Cox PH
    feats = ["price_z", "tickets_z", "month_to_month"]
    Xdf = pd.DataFrame({
        "price_z": stats.zscore(df["monthly_price"]),
        "tickets_z": stats.zscore(df["support_tickets"].astype(float)),
        "month_to_month": group.astype(float),
    })
    beta, se, z, pv = cox_ph(Xdf.to_numpy(), time, event)
    truth = json.loads((ROOT / "data" / "truth.json").read_text())

    print("\nCox proportional-hazards model:")
    print(f"{'covariate':<16} {'coef':>7} {'HR':>7} {'true HR':>8} {'p':>9}")
    cox_out = {}
    for f, b, s, pp in zip(feats, beta, se, pv):
        hr = float(np.exp(b))
        cox_out[f] = {"coef": round(float(b), 3), "hazard_ratio": round(hr, 3),
                      "p_value": float(f"{pp:.2e}")}
        print(f"{f:<16} {b:>7.3f} {hr:>7.3f} "
              f"{truth['true_hazard_ratios'][f]:>8.3f} {pp:>9.2e}")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(
        {"logrank": {"chi2": round(chi2, 2), "p_value": float(f"{p:.2e}")},
         "cox": cox_out, "true_hazard_ratios": truth["true_hazard_ratios"]},
        indent=2))

    plt.figure(figsize=(8, 5))
    for g, name in [(1, "month-to-month"), (0, "annual")]:
        t, s = kaplan_meier(time[group == g], event[group == g])
        plt.step(np.r_[0, t], np.r_[1, s], where="post", label=name)
    plt.xlabel("months"); plt.ylabel("survival probability S(t)")
    plt.title(f"Kaplan-Meier survival by contract (log-rank p={p:.1e})")
    plt.legend(); plt.ylim(0, 1); plt.tight_layout()
    plt.savefig(REPORTS / "survival_curves.png", dpi=110)
    print(f"\nWrote {REPORTS/'metrics.json'} and {REPORTS/'survival_curves.png'}")


if __name__ == "__main__":
    main()
