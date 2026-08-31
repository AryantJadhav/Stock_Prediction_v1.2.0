import sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

b_path = r'd:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\production\predictions\2026-08-04\branch_b_predictions.parquet'
a_path = r'd:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\production\assembler\assembler_predictions.parquet'

df_b = pd.read_parquet(b_path)
df_a = pd.read_parquet(a_path)

# Pick a random date
dates = df_b['prediction_timestamp'].unique()
np.random.seed(123)
random_date = pd.Timestamp(np.random.choice(dates))

df_b_date = df_b[(df_b['prediction_timestamp'] == random_date) & (df_b['horizon'] == 'h10')]
sample_companies = np.random.choice(df_b_date['company_id'].unique(), size=5, replace=False)

sample_b = df_b_date[df_b_date['company_id'].isin(sample_companies)].sort_values('cross_sectional_rank')
df_a_date = df_a[(df_a['prediction_timestamp'] == random_date) & (df_a['horizon'] == 'h10')]
sample_a = df_a_date[df_a_date['company_id'].isin(sample_companies)]

merged = pd.merge(sample_b, sample_a[['company_id', 'composite_confidence', 'assembler_decision', 'fuzzy_lot_scale']], on='company_id', how='left')

print('='*90)
print(f'   RANDOM LIVE TEST RUN ON DATE: {random_date.date()} (10-Day Strategic Horizon)')
print('='*90)

for idx, row in merged.iterrows():
    cid = str(row['company_id']).upper()
    sec = str(row['sector'])
    rank = int(row['cross_sectional_rank'])
    tot = int(df_b_date['company_id'].nunique())
    pct = float(row['cross_sectional_percentile']) * 100.0
    q50 = float(row['relative_return_q50']) * 100.0
    q10 = float(row['relative_return_q10']) * 100.0
    q90 = float(row['relative_return_q90']) * 100.0
    iqr = float(row['uncertainty_iqr']) * 100.0
    reg = str(row['market_regime'])
    conf = float(row['composite_confidence']) * 100.0 if not pd.isna(row['composite_confidence']) else 0.0
    dec = str(row['assembler_decision']) if not pd.isna(row['assembler_decision']) else 'N/A'
    lot = float(row['fuzzy_lot_scale']) if not pd.isna(row['fuzzy_lot_scale']) else 0.0

    print(f"\n[STOCK] Symbol: {cid}")
    print(f"   - Sector:                 {sec}")
    print(f"   - Cross-Sectional Rank:  #{rank} / {tot} (Percentile: {pct:.1f}%)")
    print(f"   - Median Forecast (q50): {q50:+.2f}% relative return vs market")
    print(f"   - Forecast 80% Range:    [{q10:+.2f}% (downside q10) to {q90:+.2f}% (upside q90)]")
    print(f"   - Model Uncertainty IQR: {iqr:.2f}% width")
    print(f"   - Market Regime Context: {reg}")
    print(f"   ------------------------------------------------------------")
    print(f"   - XGBoost Confidence:    {conf:.1f}%")
    print(f"   - Main Assembler Action: {dec}")
    print(f"   - Dynamic Risk Lot Size: {lot:.2f} (Position Allocation: {lot*100.0:.0f}%)")
