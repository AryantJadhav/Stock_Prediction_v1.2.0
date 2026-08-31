#!/usr/bin/env python3
"""Check data_quality_summary if it exists."""
import mysql.connector

conn = mysql.connector.connect(host="localhost", port=3306, user="root",
                                password="Madhura@2105", database="stock_data")
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='stock_data' AND table_name='data_quality_summary'")
exists = cursor.fetchone()[0]
print(f"data_quality_summary exists: {exists}")

if exists:
    cursor.execute("SELECT COUNT(*) FROM data_quality_summary")
    print(f"Quality rows: {cursor.fetchone()[0]}")
    
    cursor.execute("""
        SELECT schema_variant, COUNT(*) as cnt, SUM(total_rows) as tot_rows, 
               SUM(invalid_price_range_count) as inv, SUM(null_timestamp_count) as null_ts,
               SUM(null_volume_count) as null_vol, SUM(negative_volume_count) as neg_vol
        FROM data_quality_summary 
        GROUP BY schema_variant
    """)
    for r in cursor.fetchall():
        print(f"  Schema={r[0]}: tables={r[1]}, rows={r[2]}, invalid_ohlc={r[3]}, null_ts={r[4]}, null_vol={r[5]}, neg_vol={r[6]}")
    
    # Date ranges for standard schema tables
    cursor.execute("""
        SELECT table_name, total_rows FROM data_quality_summary 
        WHERE schema_variant='standard' 
        ORDER BY total_rows DESC LIMIT 15
    """)
    print("\nLargest standard tables:")
    for r in cursor.fetchall():
        print(f"  {r[0]}: {r[1]} rows")
    
    cursor.execute("""
        SELECT table_name, total_rows FROM data_quality_summary 
        WHERE schema_variant='standard' 
        ORDER BY total_rows ASC LIMIT 15
    """)
    print("\nSmallest standard tables:")
    for r in cursor.fetchall():
        print(f"  {r[0]}: {r[1]} rows")

# Also check a sample standard table directly
print("\n=== Sample standard table: reliance ===")
cursor.execute("DESCRIBE reliance")
for r in cursor.fetchall():
    print(f"  {r}")
cursor.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM reliance")
mn, mx, cnt = cursor.fetchone()
print(f"Date range: {mn} to {mx}, rows: {cnt}")
cursor.execute("SELECT date FROM reliance ORDER BY date LIMIT 10")
for r in cursor.fetchall():
    print(f"  {r[0]}")
cursor.execute("SELECT date FROM reliance WHERE date >= '2025-06-01' ORDER BY date LIMIT 10")
print("\nRecent dates:")
for r in cursor.fetchall():
    print(f"  {r[0]}")

# Hour distribution
cursor.execute("SELECT HOUR(date) hr, COUNT(*) FROM reliance GROUP BY hr ORDER BY hr")
print("\nHour distribution:")
for r in cursor.fetchall():
    print(f"  Hour {r[0]:02d}: {r[1]} bars")

# Trading days
cursor.execute("SELECT COUNT(DISTINCT DATE(date)) FROM reliance")
print(f"Trading days: {cursor.fetchone()[0]}")

# Zero vol
cursor.execute("SELECT COUNT(*) FROM reliance WHERE volume = 0 OR volume IS NULL")
print(f"Zero/null volume: {cursor.fetchone()[0]}")

# Invalid OHLC
cursor.execute("SELECT COUNT(*) FROM reliance WHERE high < low OR open < low OR close < low OR open > high OR close > high")
print(f"Invalid OHLC: {cursor.fetchone()[0]}")

conn.close()
