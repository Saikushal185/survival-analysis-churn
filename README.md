# ⏳ Survival Analysis — Subscription Churn

Time-to-event modeling of subscription churn with proper **right-censoring**.
Implements the three workhorses of survival analysis **from scratch** —
**Kaplan-Meier** curves, the **log-rank test**, and a **Cox proportional-
hazards** model fit by partial-likelihood maximization — and verifies the Cox
coefficients against the known data-generating hazard ratios.

## What this project demonstrates
- **Censoring done right** — subscriptions still active at the study horizon
  contribute to the risk set without an event, instead of being dropped or
  mislabeled.
- **Kaplan-Meier** — non-parametric survival curves S(t) per contract group.
- **Log-rank test** — a principled significance test for the gap between curves.
- **Cox PH from scratch** — Breslow partial likelihood optimized with SciPy,
  yielding interpretable **hazard ratios** with standard errors and p-values.
- **Ground-truth recovery** — the fitted hazard ratios land on the true ones.

