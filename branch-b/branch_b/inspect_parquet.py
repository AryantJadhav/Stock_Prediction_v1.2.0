import pandas as pd

def main():
    path = "/app/production/predictions/2026-08-04/branch_b_predictions.parquet"
    df = pd.read_parquet(path)
    print("=== PRODUCTION PARQUET SCHEMA INSPECTION ===")
    print(f"Total Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    print("\nDataFrame Info:")
    df.info()
    print("\nFirst 2 Sample Rows:")
    print(df.head(2).T)

if __name__ == "__main__":
    main()
