"""Synthetic subscription survival data with right-censoring.

Time-to-churn is drawn from an exponential model whose hazard depends on three
covariates (monthly price, number of support tickets, and contract type) via a
proportional-hazards structure with known coefficients. Subscriptions still
active at the study horizon are right-censored (event = 0). The true betas are
saved so the Cox model's recovery can be checked.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "subscriptions.csv"
TRUTH = ROOT / "data" / "truth.json"
SEED = 31
N = 3000
HORIZON = 24.0  # months of observation
# true log-hazard-ratio per (standardized) covariate
BETA = {"price_z": 0.6, "tickets_z": 0.8, "month_to_month": 1.1}
BASE_RATE = 0.03
RNG = np.random.default_rng(SEED)
