#!/usr/bin/env python3
"""Branch-C Targeted Audit — fast, focused on non-empty tables & quality."""
import mysql.connector
from collections import defaultdict

DB = "stock_data"
conn = mysql.connector.connect(host="localhost", port=3306, user="root",
                                password="Madhura@2105", database=DB)
cursor = conn.cursor()

# Get all tables
cursor.execute("SHOW TABLES")
all_tables = sorted(t[0] for t in cursor.fetchall())
meta = {"company", "company_index", "index_master", "app_settings"}
price_tables = [t for t in all_tables if t not in meta]

# Use info_schema for fast row counts instead of COUNT(*)
cursor.execute("""
    SELECT table_name, table_rows 
    FROM information_schema.tables 
    WHERE table_schema = %s AND table_type = 'BASE TABLE'
    ORDER BY table_name
""", (DB,))
table_rows = {r[0]: r[1] for r in cursor.fetchall()}

non_empty_prices = [t for t in price_tables if table_rows.get(t, 0) > 0]
empty_prices = [t for t in price_tables if table_rows.get(t, 0) == 0]

print(f"=== stock_data: {len(price_tables)} price tables ===")
print(f"Non-empty: {len(non_empty_prices)}")
print(f"Empty: {len(empty_prices)}")
print(f"Non-empty tables: {non_empty_prices}")

# Company info
cursor.execute("SELECT COUNT(*) FROM company")
print(f"\nCompanies: {cursor.fetchone()[0]}")
cursor.execute("SELECT symbol FROM company ORDER BY symbol")
all_symbols = [r[0] for r in cursor.fetchall()]

# Check schema for first non-empty table
if non_empty_prices:
    sample = non_empty_prices[0]
    cursor.execute(f"DESCRIBE `{sample}`")
    cols = [c[0] for c in cursor.fetchall()]
    print(f"\nSchema ({sample}): {cols}")

# Get date ranges for ALL non-empty tables (fast using indexed column)
print(f"\n=== Date Ranges ===")
for tbl in non_empty_prices:
    cursor.execute(f"DESCRIBE `{tbl}`")
    cols_info = cursor.fetchall()
    col_names = [c[0] for c in cols_info]
    dc = "record_date" if "record_date" in col_names else "date"
    try:
        cursor.execute(f"SELECT MIN(`{dc}`), MAX(`{dc}`), COUNT(*) FROM `{tbl}`")
        mn, mx, cnt = cursor.fetchone()
        print(f"  {tbl}: {cnt:>10,} rows | {mn} -> {mx} | col={dc}")
    except Exception as e:
        print(f"  {tbl}: ERROR {e}")

# Detailed quality for a well-known stock
for test in non_empty_prices[:3]:
    cursor.execute(f"DESCRIBE `{test}`")
    ci = cursor.fetchall()
    cn = [c[0] for c in ci]
    dc = "record_date" if "record_date" in cn else "date"
    oc = "open_price" if "open_price" in cn else "open"
    hc = "high_price" if "high_price" in cn else "high"
    lc = "low_price" if "low_price" in cn else "low"
    cc = "close_price" if "close_price" in cn else "close"
    
    print(f"\n=== Quality: {test} ===")
    
    # Zero volume
    cursor.execute(f"SELECT COUNT(*) FROM `{test}` WHERE volume = 0 OR volume IS NULL")
    zv = cursor.fetchone()[0]
    print(f"  Zero/NULL volume: {zv}")
    
    # Invalid OHLC
    cursor.execute(f"""
        SELECT COUNT(*) FROM `{test}` 
        WHERE `{hc}` < `{lc}` OR `{oc}` < `{lc}` OR `{cc}` < `{lc}`
           OR `{oc}` > `{hc}` OR `{cc}` > `{hc}`
    """)
    inv = cursor.fetchone()[0]
    print(f"  Invalid OHLC: {inv}")
    
    # Duplicates
    cursor.execute(f"SELECT COUNT(*) FROM (SELECT `{dc}`, COUNT(*) c FROM `{test}` GROUP BY `{dc}` HAVING c > 1) dup")
    dup = cursor.fetchone()[0]
    print(f"  Duplicate timestamps: {dup}")
    
    # Hour distribution
    cursor.execute(f"SELECT HOUR(`{dc}`) hr, COUNT(*) FROM `{test}` GROUP BY hr ORDER BY hr")
    hrs = cursor.fetchall()
    print(f"  Hours: {dict(hrs)}")
    
    # Trading days
    cursor.execute(f"SELECT COUNT(DISTINCT DATE(`{dc}`)) FROM `{test}`")
    td = cursor.fetchone()[0]
    print(f"  Trading days: {td}")
    
    # Sample timestamps
    cursor.execute(f"SELECT `{dc}` FROM `{test}` WHERE `{dc}` >= '2025-06-01' ORDER BY `{dc}` LIMIT 10")
    dates = cursor.fetchall()
    print(f"  Sample recent times: {[str(d[0]) for d in dates]}")

conn.close()
print("\n=== Targeted Audit Complete ===")
