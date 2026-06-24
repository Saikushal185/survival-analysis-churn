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
