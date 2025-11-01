
IDS
================================

Contents:
- data/mini_ids_sample.csv : small example dataset (10 rows)
- src/preprocess.py
- src/train_xgb.py
- src/evaluate.py
- app_visualize.py
- requirements.txt

Quickstart:
1. pip install -r requirements.txt
2. python src/train_xgb.py --input data/mini_ids_sample.csv
3. python src/evaluate.py --model outputs/xgb_model.joblib --test data/mini_ids_sample.csv
4. streamlit run app_visualize.py

To use CIC-IDS2017 instead of the sample, download the CSV and pass its path to --input.
