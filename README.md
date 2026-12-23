![CI](https://github.com/poornamushigeri/fraudshield/actions/workflows/ci.yml/badge.svg)

# FraudShield

Fraud risk scoring for online bank account applications. The model ranks applications so that analysts with limited review capacity look at the riskiest ones first. It supports human review and makes no automatic accept or reject decision.

This is a methodology project on synthetic benchmark data. It is not a deployable fraud system.

![Analyst dashboard review queue](docs/dashboard.png)

## Results

Test months 6-7, evaluated once: 205,011 applications, 1.40% fraud.

| Metric | Value | 95% interval |
|---|---|---|
| PR-AUC | 0.187 | 0.172-0.201 |
| Recall at 5% false-positive rate | 0.540 | 0.521-0.559 |
| Recall in top 5% | 0.511 | - |

Reviewing the top 5% of applications catches about 51% of fraud. About 14% of those reviewed are fraud.

Model choice, on validation month 5:

| Model | PR-AUC | Recall at 5% FPR |
|---|---|---|
| Dummy | 0.012 | 0.045 |
| Red-flag rules | 0.024 | 0.152 |
| Logistic regression | 0.159 | 0.510 |
| Gradient-boosted trees (selected) | 0.184 | 0.530 |

## Key decisions

- **Time-based split:** train on months 0-4, validate on month 5, test on months 6-7. The final model was retrained on months 0-5.
- **Age is not a model input.** It gave no accuracy gain.
- **Scores rank applications.** They are not shown as probabilities.
- **Review budget:** the top 5% is an operating choice, since real fraud and review costs are unknown.

## What it includes

- FastAPI scoring service with risk bands and reason codes
- PostgreSQL storage of predictions and later outcomes
- Streamlit dashboard: review queue, band mix, drift and test results
- MLflow tracking, Docker Compose, tests and GitHub Actions CI

## Limitations

- **Age gap:** honest applicants aged 50 and over are flagged more often (8.4% vs 3.6%), even without age as an input.
- **Drift:** 5 of 33 features had PSI above 0.25 in month 7, mostly rolling-window counts. Recall did not fall in months 6-7, which does not show it would hold on real data.
- **Synthetic data and hypothetical costs:** no real-world performance or savings are claimed.

## How to run

Needs Python 3.14 and Docker.

1. Download the Base variant of the Bank Account Fraud (BAF) dataset from Kaggle and save it as `data/Base.csv`.
2. Set up and build the model files:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.build_dataset
python -m src.train
python -m src.bands
python -m src.background
```

3. Start the database and API, add demo data and open the dashboard:

```bash
docker compose up -d --build       # API docs at http://127.0.0.1:8000/docs
python -m src.seed_demo
streamlit run dashboard/app.py
```

4. Run the tests with `python -m pytest -q`.

## Reports

- [Data audit](reports/data_audit.md)
- [Evaluation protocol](reports/evaluation_protocol.md)
- [Model selection](reports/model_selection.md)
- [Threshold analysis](reports/threshold_analysis.md)
- [Validation report](reports/validation_report.md) (draft)

## Data and attribution

Bank Account Fraud (BAF) suite, Base variant. Jesus, Pombal, Alves, Cruz, Saleiro, Ribeiro, Gama, Bizarro (2022), "Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation", NeurIPS 2022 Datasets and Benchmarks. License: CC BY-NC-ND 4.0. The data is not stored in this repository.