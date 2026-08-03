# MySQL training setup

Branch A reads candle data from the existing `stock_data` database. Current
symbol tables use `record_date` and `close_price`, so no migration is needed.

Create a dedicated read-only account (run once as a database administrator):

```sql
CREATE USER 'branch_a_reader'@'localhost' IDENTIFIED BY 'choose-a-long-secret';
GRANT SELECT ON stock_data.* TO 'branch_a_reader'@'localhost';
```

Set credentials in your shell, not source control:

```powershell
$env:BRANCH_A_MYSQL_HOST = '127.0.0.1'
$env:BRANCH_A_MYSQL_PORT = '3306'
$env:BRANCH_A_MYSQL_DATABASE = 'stock_data'
$env:BRANCH_A_MYSQL_USER = 'branch_a_reader'
$env:BRANCH_A_MYSQL_PASSWORD = 'your-secret'
```

Install the additional connector alongside the Branch A requirements:

```powershell
pip install mysql-connector-python
```

Then train from an existing table such as `TRIVENI`:

```powershell
python -m app.mysql_training --table TRIVENI --output artifacts\branch_a_triveni_v1.pt
```

The service performs a read-only chronological query and rejects table names
that are not simple identifiers. It retains the 80/20 chronological split;
the reported accuracy is validation-only and is not trading evidence.
