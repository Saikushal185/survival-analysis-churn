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


def main():
    price = RNG.normal(55, 18, N)
    tickets = RNG.poisson(2.0, N)
    month_to_month = RNG.binomial(1, 0.55, N)

    price_z = (price - price.mean()) / price.std()
    tickets_z = (tickets - tickets.mean()) / (tickets.std() + 1e-9)

    lp = (BETA["price_z"] * price_z + BETA["tickets_z"] * tickets_z
          + BETA["month_to_month"] * month_to_month)
    rate = BASE_RATE * np.exp(lp)
    true_time = RNG.exponential(1 / rate)

    duration = np.minimum(true_time, HORIZON)
    event = (true_time <= HORIZON).astype(int)
