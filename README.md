# Explainable and Profit-Aware Customer Churn Prediction

Code for the paper by Muhammed Muneer Jimoh and Joshua Olugbenga Fatogun.

## Data
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from https://www.kaggle.com/datasets/blastchar/telco-customer-churn and place it in `data/`.
The data are not redistributed here; please obtain them from the original source under its licence.

## Run
```
pip install -r requirements.txt
cd code
python run_churn.py --data ../data/WA_Fn-UseC_-Telco-Customer-Churn.csv --out ../results
```
All tables (CSV) and figures (PNG) used in the paper are written to `results/`. A fixed random seed is used.

## Files
- `code/run_churn.py` – full analysis
- `results/` – outputs (created when the script runs)
