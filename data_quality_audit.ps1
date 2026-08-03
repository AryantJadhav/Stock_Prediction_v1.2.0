$ErrorActionPreference = 'Stop'

$mappingSql = @'
WITH stock_tables AS (
  SELECT t.table_name,
    CASE
      WHEN t.table_name = '360one_minute' THEN '360ONE'
      WHEN t.table_name = 'akzoindia' THEN 'JSWDULUX'
      WHEN t.table_name IN ('arem', 'arem_new') THEN 'ARE&M'
      WHEN t.table_name = 'gujgasltd' THEN 'GUJENERGY'
      WHEN t.table_name IN ('gvtd', 'gvtd_new') THEN 'GVT&D'
      WHEN t.table_name IN ('jkbank', 'jkbank_new') THEN 'J&KBANK'
      WHEN t.table_name IN ('ltim', 'ltm') THEN 'LTM'
      WHEN t.table_name IN ('mm', 'mm_new') THEN 'M&M'
      WHEN t.table_name IN ('mmfin', 'mmfin_new') THEN 'M&MFIN'
      ELSE UPPER(t.table_name)
    END AS expected_symbol,
    CASE WHEN EXISTS (
      SELECT 1 FROM information_schema.columns c
      WHERE c.table_schema = 'stock_data'
        AND c.table_name = t.table_name
        AND c.column_name = 'record_date'
    ) THEN 'legacy' ELSE 'standard' END AS schema_variant
  FROM information_schema.tables t
  WHERE t.table_schema = 'stock_data'
    AND t.table_type = 'BASE TABLE'
    AND t.table_name NOT IN (
      'company', 'company_index', 'company_master', 'index_master',
      'news_features', 'data_quality_summary', 'data_quality_issue'
    )
)
SELECT st.table_name, c.company_id, st.schema_variant
FROM stock_tables st
JOIN company c ON c.symbol = st.expected_symbol
LEFT JOIN data_quality_summary q ON q.table_name = st.table_name
WHERE q.table_name IS NULL
ORDER BY st.table_name;
'@

$mappings = @(& mysql --protocol=TCP --host=localhost --user=root --database=stock_data --batch --skip-column-names -e $mappingSql)
if ($LASTEXITCODE -ne 0) { throw 'Unable to obtain remaining historical-table mappings.' }

foreach ($line in $mappings) {
  $parts = $line -split "`t"
  if ($parts.Count -ne 3) { throw "Invalid mapping row: $line" }

  $table = $parts[0]
  $tableSql = '`' + $table + '`'
  $companyId = [int]$parts[1]
  $variant = $parts[2]
  $volume = '`volume`'

  if ($variant -eq 'standard') {
    $timestamp = '`date`'; $open = '`open`'; $high = '`high`'; $low = '`low`'; $close = '`close`'
  } else {
    $timestamp = '`record_date`'; $open = '`open_price`'; $high = '`high_price`'; $low = '`low_price`'; $close = '`close_price`'
  }

  $partial = "($open IS NULL OR $high IS NULL OR $low IS NULL OR $close IS NULL)"
  $allNull = "($open IS NULL AND $high IS NULL AND $low IS NULL AND $close IS NULL)"
  $invalid = "($open IS NOT NULL AND $high IS NOT NULL AND $low IS NOT NULL AND $close IS NOT NULL AND ($high < $low OR $high < $open OR $high < $close OR $low > $open OR $low > $close))"

  $sql = "INSERT INTO data_quality_summary (table_name,company_id,schema_variant,scanned_at,total_rows,null_timestamp_count,null_open_count,null_high_count,null_low_count,null_close_count,null_volume_count,partial_price_count,all_price_null_count,invalid_price_range_count,negative_volume_count) SELECT '$table',$companyId,'$variant',NOW(),COUNT(*),COALESCE(SUM($timestamp IS NULL),0),COALESCE(SUM($open IS NULL),0),COALESCE(SUM($high IS NULL),0),COALESCE(SUM($low IS NULL),0),COALESCE(SUM($close IS NULL),0),COALESCE(SUM($volume IS NULL),0),COALESCE(SUM($partial),0),COALESCE(SUM($allNull),0),COALESCE(SUM($invalid),0),COALESCE(SUM($volume < 0),0) FROM $tableSql;"
  $sql | & mysql --protocol=TCP --host=localhost --user=root --database=stock_data
  if ($LASTEXITCODE -ne 0) { throw "Audit failed for table $table." }
}
