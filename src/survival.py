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
