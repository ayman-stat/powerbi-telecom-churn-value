# Telecom Retention Optimization

**Churn prediction and retention economics** · Telecom / Customer Intelligence

[![ci](https://github.com/ayman-stat/powerbi-telecom-churn-value/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-telecom-churn-value/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/telecom-churn-subscriber-value) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** Which subscribers should get a retention offer, and at what offer cost does the campaign still pay?

| Dataset / evidence | Scale or validation | Headline result |
| :--- | :--- | :--- |
| 51,047 subscribers | 0.682 challenger AUC | 58% revenue-at-risk capture in top 30% |

**Recommendation:** A $25 offer can lose money under a 2% illustrative monthly churn assumption; validate the save rate in a randomized test before scaling.

> **Evidence type: public data.** Cell2Cell (Teradata Center for CRM, Duke University): 51,047 anonymised subscribers of a US wireless carrier, with churners over-represented. Results are historical analyses or offline simulations unless explicitly identified as randomized experimental estimates. No client or employer data is used, and no deployment is claimed.

[![Subscriber base — report preview](docs/img/01-subscriber-base.png)](docs/img/01-subscriber-base.png)

**Explore:** [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Decision context

Allocate retention budget by expected incremental value rather than churn probability alone.

**Evidence boundary:** The 2% monthly churn rate is an illustrative assumption, not an observed population estimate. Save rate and intervention costs are scenario inputs, not causal results.

**Release gate:** Require a randomized retention holdout, verify current base rate and calibration, and monitor incremental margin and contact fatigue.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## Key findings

- Churn peaks at 12-17 months in service, when contracts end, and on handsets 18+ months old (34% vs 23% on new handsets).
- Customers who call the retention team churn at 45% vs 28%: a symptom, not a cure.
- Ranking by revenue at risk finds 58% of lost revenue in the top 30% of the base, vs 44% when ranking by churn risk.
- On the modelling sample, the simulator's defaults ($25 offer, 20% save rate) return $234K net. The sample over-represents churners (29%); reweighted to an illustrative 2% monthly churn rate, the same campaign loses about $80K, and only a smaller offer aimed at positive expected value pays ([notebook 03](ds/notebooks/03_retention_economics.ipynb)). Measure the save rate in a test before scaling.

## Semantic model and business intelligence

- Retention simulator with four what-if inputs (ranking method, share targeted, offer cost, save rate), backtested on the hold-out base.
- Net-value curve for both ranking methods and a measure that finds the best share under the chosen assumptions.

## Machine learning

- Gradient boosting on usage, network, care, handset, tenure, plan and credit features; no age, marital status or occupation.
- Hold-out AUC 0.67 vs 0.60 for logistic regression, in line with published results on this dataset.

## Research workflow

Three notebooks reproduce every model and simulator number in this report, then test them ([ds/README](ds/README.md), [model card](ds/model_card.md)):

- [01 EDA](ds/notebooks/01_eda.ipynb): sentinel codes, the drivers above with confidence intervals, collinearity, leakage decisions and what the over-sampled churn rate implies.
- [02 Churn model](ds/notebooks/02_churn_model.ipynb): the production model reproduced, then beaten by a tuned LightGBM (AUC 0.682 vs 0.672, paired CI +0.006 to +0.014); a prior correction to an illustrative 2% monthly churn rate; SHAP and leakage refits.
- [03 Retention economics](ds/notebooks/03_retention_economics.ipynb): the $234K default holds on the modelling sample, but on a base churning 2% a month the same campaign loses money. The notebook covers expected-value targeting with cheap offers, sensitivity, a Monte Carlo band and the A/B test that would measure the save rate.

## Research evidence

| Calibration | Targeting economics |
| :---: | :---: |
| [![Calibration](ds/figures/02-calibration.png)](ds/figures/02-calibration.png) | [![Targeting economics](ds/figures/03-targeting.png)](ds/figures/03-targeting.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Subscriber base | <img src="docs/img/01-subscriber-base.png" width="420"> |
| 2. Network & care | <img src="docs/img/02-network-care.png" width="420"> |
| 3. Churn model | <img src="docs/img/03-churn-model.png" width="420"> |
| 4. Retention economics | <img src="docs/img/04-retention-economics.png" width="420"> |
| 5. About & method | <img src="docs/img/05-about-method.png" width="420"> |

## Design

- Identity: **Telco**: a deep-teal hero band carries the action title and KPIs in white, amber marks the selected page.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [Cell2Cell (Teradata Center for CRM, Duke University)](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom): 51,047 anonymised subscribers of a US wireless carrier; churners are over-represented (modelling sample). Licence: Academic use.

The source licence does not allow redistribution, so `data/` is not committed. To rebuild it, download the source files into `.raw/` as described at the top of `etl/build_data.py`, then run the ETL.

## Reproduce the report

1. Open `TelecomChurnValue.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Build the data (step below), set the `DataSource` parameter to `Local` and `LocalDataFolder` to this repo's `data\` folder, then refresh.
3. To rebuild everything from source:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv (and models, where relevant)
python build/model.py         # writes the TMDL semantic model
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- Churn rates are relative risk, not market churn, because the sample over-represents churners.
- Retention contact is observational: there is no randomised retention test in the data.

## Related case studies

- [Olist Marketplace Performance](https://github.com/ayman-stat/powerbi-olist-marketplace): E-commerce / marketplace
- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/powerbi-bank-campaign-strategy): Banking / direct marketing
- [CVM Command Centre: retention, churn and offer experiments](https://github.com/ayman-stat/powerbi-cvm-experiments): CVM / retention / experimentation
- [Retail Network Performance](https://github.com/ayman-stat/powerbi-retail-network): Retail / store operations
- [Card Portfolio & Risk](https://github.com/ayman-stat/powerbi-card-portfolio-risk): Payments / cards / credit risk

---
## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/telecom-churn-subscriber-value) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
