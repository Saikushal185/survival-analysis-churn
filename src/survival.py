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

