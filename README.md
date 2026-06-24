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

## Demo

```text
$ python3 src/survival.py
3,000 subscriptions, 68.4% churned

Log-rank (month-to-month vs annual): chi2=314.1, p=2.81e-70

Cox proportional-hazards model:
covariate           coef      HR  true HR         p
price_z            0.600   1.821    1.822  0.00e+00
tickets_z          0.756   2.129    2.226  0.00e+00
month_to_month     1.072   2.922    3.004  0.00e+00
```

Month-to-month customers churn ~2.9× faster than annual ones; each standard
deviation of price or support tickets also sharply raises the hazard — and the
recovered hazard ratios match the values baked into the generator.
`reports/survival_curves.png` shows the Kaplan-Meier curves diverging.

## Methods

| Method | Where | Idea |
|---|---|---|
| Kaplan-Meier | `src/survival.py` | non-parametric S(t) with censoring |
| Log-rank test | `src/survival.py` | chi-square test between two curves |
| Cox PH | `src/survival.py` | Breslow partial-likelihood hazard model |

## Project structure
```
survival-analysis-churn/
├── data/
│   ├── subscriptions.csv   # generated duration, event, covariates
│   └── truth.json          # true hazard ratios
├── src/
│   ├── generate_data.py    # proportional-hazards survival times + censoring
│   └── survival.py         # KM + log-rank + Cox PH, hazard ratios, plot
├── reports/                # metrics.json, survival_curves.png
├── requirements.txt
├── torun.txt
└── license.md
```

## Run it
```bash
./run.sh        # or see torun.txt
```

**Production swap**: use `lifelines` or `scikit-survival` for tied-event
handling and diagnostics, add time-varying covariates, and score individual
customers' predicted survival for proactive retention.
