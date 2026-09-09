# stock_data.CORRUPT-DO-NOT-RESTORE-2026-08-07.sql

**Do not import this file.** It is kept only as evidence of a defect.

## What is wrong with it

The 2026 timestamps carry a day/month parse swap applied inconsistently, which
puts rows in the future and reorders the trading calendar. Verified by counting
two markers in the file itself:

| marker | occurrences | meaning |
|---|---|---|
| `2026-12-03 15:29` | **462** | a date that does not exist in the real data |
| `2026-04-08 15:29` | 31 | the genuine last bar |

The real 2026 calendar reads `01-01, 01-02, 01-05, 01-06, 01-07 ... 04-08`.
This dump produces `01-01, 01-02, 01-04, 01-13, 01-14 ... 11-02, 12-01, 12-03`.

## What it caused

The RTX 4090 server's `stock_data` was imported from this file and carried
**1,366,993 future-dated rows across 488 of 497 tables** until 2026-09-03. Row
counts and per-year totals matched the correct database exactly, so the
divergence was invisible to every check short of comparing dates directly.

Branch A's 38.7-hour run (523 companies, 317 models reported "usable") trained
on that data. Those models are superseded for this reason as well as the
train/validation leak fixed in commit 8f750c59.

## What to use instead

Dump the corrected database on the RTX 3050 machine, which has zero future-dated
rows and is the source Branch C was verified against (cross-check PASS 529/529
over 679,676 dates). Verify any dump BEFORE importing it:

```bash
gzip -cd <dump>.sql.gz | grep -ac "2026-12-03 15:29"   # must be 0
```

Importing an unverified dump is what produced this situation.
