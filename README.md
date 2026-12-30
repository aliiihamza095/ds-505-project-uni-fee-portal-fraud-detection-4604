# DS-505 Project: University Fee Portal Fraud Detection

**TODO before submission:** push this folder to a GitHub repository
named `DS-505-project-2345`, then paste the repository link + final
commit hash below and in the report.

- Git repository: https://github.com/<your-username>/DS-505-project-2345
- Final commit hash: 56176ae9c734cb2225b47ed820352019f42d5840 (update after your final commit)
- Student roll no: 2345

## Scenario
University fee portal payments. Compulsory fraud patterns: duplicate
challan payments, many students paid through one account, refund
requested right after payment — plus amount mismatch with the challan,
night-time bulk payments, and fraud that looks normal. Some genuine
payments look suspicious (parent paying for siblings, deadline night).

## Project structure
```
src/generate_data.py   Seeded synthetic data generator + data dictionary
src/features.py        Feature engineering + preprocessing pipeline
src/rules.py           7 business rules + Approve/Review/Block + costs
src/train.py           Baseline, Logistic Regression, Random Forest,
                       Isolation Forest; cost-based threshold
src/benchmark.py       Public benchmark experiment (OpenML creditcard)
src/eda.py             EDA checks (assertions) + 4 captioned plots
src/predict.py         Score a CSV -> decision + reason per row
src/make_report.py     Build the PDF report
notebooks/analysis.ipynb  Notebook that runs top to bottom
dashboard/app.py       Streamlit dashboard (Level 2, Option A)
tests/test_project.py  8 pytest unit tests
data/sample_transactions.csv  Small sample (1,000 rows)
models/fraud_model.joblib     Saved model + review threshold
reports/               Results, figures, DS505_Report.pdf
```

## Setup (Windows, virtual environment)
Run these in PowerShell inside the project folder, so this project's
libraries stay separate from your other projects:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
If PowerShell blocks activation, first run:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
Activate again in every new terminal. `deactivate` leaves the
environment. Never upload `.venv` to GitHub.

## Setup (Linux/macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## How to run
```bash
python src/generate_data.py          # writes data/transactions.csv
cd src && python eda.py && python train.py && cd ..
python src/benchmark.py              # public benchmark (downloads data)
python src/predict.py --input data/sample_transactions.csv \
    --output reports/scored_sample.csv
python -m pytest tests/ -q
python -m streamlit run dashboard/app.py   # dashboard
cd src && python make_report.py      # rebuild PDF report
```

## Results (held-out test set)
See `reports/results.json` and the PDF report. Random Forest is the
best model; the review threshold is chosen by minimising expected
cost (missed fraud PKR 40,000 vs manual review PKR 1,000).

## Ethics note
Blocking a genuine student can delay enrolment and cause late-fee
penalties, so only clear abuse is hard-blocked; the rest goes to human
review with a reason. Data is synthetic; no real student/bank data.
