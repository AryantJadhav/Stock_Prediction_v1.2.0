package com.stockapp.backend.maintenance;

import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;

import java.sql.Timestamp;
import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.YearMonth;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Repair day/month transposed timestamps in the per-symbol OHLCV tables.
 *
 * WHAT WENT WRONG
 *
 * Sharekhan sends trade dates as "12/3/2026" -- day first, unpadded. Whatever
 * originally populated these tables parsed them with pandas, and pandas defers
 * to dateutil, which reads MONTH first and only falls back to day-first when
 * the leading field exceeds 12 (dateutil/parser/_parser.py:558):
 *
 *     "12/3/2026" -> 3 December 2026     WRONG
 *     "13/3/2026" -> 13 March 2026       right, by accident
 *
 * So every trade date falling on the 1st to the 12th of a month was silently
 * transposed, and every date from the 13th onward survived. Roughly 40% of
 * every table. On HDFCBANK that was 223,240 of 557,036 rows, and it put 62,557
 * rows on Saturdays and Sundays -- days the NSE has never traded.
 *
 * The current Java ingestion parses correctly (d/M/yyyy), so this is a one-time
 * repair of inherited data rather than an ongoing leak.
 *
 * WHY IT MATTERS MORE THAN IT LOOKS
 *
 * Branch A splits chronologically and purges around the boundary so the model
 * cannot see the future. With 40% of rows carrying the wrong date, the ordering
 * is not chronological, the purge purges nothing, and future bars sit in the
 * training set. Every accuracy figure produced before this repair describes a
 * task nobody meant to set.
 *
 * THE ALGORITHM, AND WHY IT IS NOT JUST ONE SWAP
 *
 * The obvious repair -- swap month and day wherever day <= 12 -- is right about
 * 99% of the time and wrong in two specific ways, both found by running it on
 * HDFCBANK and inspecting what was left:
 *
 *   1. A date like 2020-06-01 is ambiguous. It is either a correct 1 June or a
 *      transposed 6 January. Blanket-swapping breaks the correct ones. These
 *      show up afterwards as rows landing on a weekend, or before the day the
 *      series actually starts.
 *
 *   2. A few rows were already junk before any of this -- weekend-dated with
 *      day > 12, so no swap touches them, and partial row counts (60, 105)
 *      rather than a full session's 375.
 *
 * So the repair runs in four passes:
 *
 *      1. swap every row with day <= 12
 *      2. un-swap any row that landed on a weekend      (swap is its own inverse)
 *      3. un-swap any row that landed before the dense start of the series
 *      4. delete whatever is still weekend-dated        (unrecoverable)
 *
 * then VERIFIES, and rolls the table back if verification fails. Passes 2 and 3
 * must precede 4, or step 4 deletes the rows step 2 was about to rescue.
 *
 * USAGE
 *
 *   Dry run, every table, changes nothing:
 *     java -jar backend.jar --repair-dates
 *
 *   One table, to see the plan before trusting it:
 *     java -jar backend.jar --repair-dates --tables=hdfcbank
 *
 *   Commit:
 *     java -jar backend.jar --repair-dates --apply
 *
 * Dry run is the default deliberately. The operation is irreversible and there
 * is no undo beyond a mysqldump.
 */
@Component
public class DateRepairTool implements ApplicationRunner {

    /** A full NSE session: 09:15 to 15:29 inclusive. */
    private static final int FULL_SESSION_ROWS = 375;

    /**
     * A year of NSE trading is 246-252 days. Anything outside this after repair
     * means dates moved into a year they do not belong in, which is exactly the
     * failure the verification exists to catch.
     */
    private static final int MIN_TRADING_DAYS_PER_YEAR = 235;
    private static final int MAX_TRADING_DAYS_PER_YEAR = 258;

    /**
     * The series "starts" at the first date followed by a dense run of trading
     * days. Rows before that are strays from the transposition, not history:
     * on HDFCBANK, 18 days appeared in January-March 2020 for a series that
     * genuinely begins in April.
     */
    private static final int DENSE_WINDOW_DAYS = 45;
    private static final int DENSE_WINDOW_MINIMUM = 20;

    /**
     * How many days before the dense start can still be called strays.
     *
     * HDFCBANK had 18, scattered over three months. A number far above that
     * means the dense start is not the start of the series at all, and acting
     * on it would revert real repairs rather than remove strays.
     */
    private static final int MAX_STRAY_DAYS = 60;

    private final JdbcTemplate jdbc;

    public DateRepairTool(JdbcTemplate jdbc) {
        this.jdbc = jdbc;
    }

    @Override
    public void run(ApplicationArguments arguments) {
        if (!arguments.containsOption("repair-dates")) return;

        boolean apply = arguments.containsOption("apply");
        List<String> tables = arguments.containsOption("tables")
                ? List.of(arguments.getOptionValues("tables").get(0).split(","))
                : discoverTables();

        // WHICH DATABASE, stated first and unmissably.
        //
        // This project has two: Stock_market_new_data, written by the Java
        // ingestion and correct, and stock_data, written years ago by a pandas
        // loader and carrying the transposed dates. The backend defaults to the
        // former, so the first run of this tool scanned 2,066 tables, reported
        // "already clean 2066, failed 0", and was entirely right -- about a
        // database nobody wanted repaired.
        //
        // A maintenance tool that can silently operate on the wrong database is
        // one bad afternoon away from repairing the wrong thing, and the output
        // gave no way to tell. So it leads with the answer.
        String schema = jdbc.queryForObject("SELECT DATABASE()", String.class);

        System.out.println("=".repeat(72));
        System.out.println("date repair  " + (apply ? "APPLY (irreversible)" : "DRY RUN (no changes)"));
        System.out.println("database: " + schema);
        System.out.println("tables:   " + tables.size());
        if (schema != null && schema.equalsIgnoreCase("Stock_market_new_data")) {
            System.out.println();
            System.out.println("NOTE: this is the database the Java ingestion writes, and its date");
            System.out.println("      parser is correct -- it is expected to be clean. The");
            System.out.println("      transposed dates are in the OLDER database, which Branch A");
            System.out.println("      trains from. Target it explicitly:");
            System.out.println("          --MARKET_DB=stock_data");
        }
        if (!apply) {
            System.out.println();
            System.out.println("Re-run with --apply to commit. Take a mysqldump first.");
        }
        System.out.println("=".repeat(72));

        int repaired = 0, clean = 0, failed = 0;
        for (String table : tables) {
            try {
                Outcome outcome = process(table.trim(), apply);
                switch (outcome) {
                    case REPAIRED -> repaired++;
                    case ALREADY_CLEAN -> clean++;
                    case FAILED -> failed++;
                }
            } catch (Exception error) {
                failed++;
                System.out.println("  " + table + ": ERROR " + error.getClass().getSimpleName()
                        + ": " + error.getMessage());
            }
        }

        System.out.println("=".repeat(72));
        System.out.println((apply ? "repaired " : "would repair ") + repaired
                + ", already clean " + clean + ", failed " + failed);
        System.out.println("=".repeat(72));
    }

    private enum Outcome { REPAIRED, ALREADY_CLEAN, FAILED }

    /**
     * Only tables that are actually per-symbol price tables.
     *
     * Joined against `company` rather than taken from information_schema alone,
     * so `index_master`, `company_index` and anything else in the schema is not
     * handed to a tool that rewrites a `date` column.
     */
    private List<String> discoverTables() {
        // BOTH naming conventions. Price tables in this database are named
        // either `SYMBOL` or `SYMBOL_minute`, depending on which tool created
        // them, and train_all accepts both -- so a repair that matched only the
        // first left roughly 23 tables corrupt while reporting success, and
        // Branch A would have trained on them without complaint.
        //
        // The join, not a LIKE: `SYMBOL_minute` matched by pattern would also
        // catch unrelated tables, and this statement rewrites a date column.
        return jdbc.queryForList("""
                SELECT DISTINCT t.table_name
                FROM company AS c
                INNER JOIN information_schema.tables AS t
                    ON t.table_schema = DATABASE()
                   AND (UPPER(t.table_name) = UPPER(c.symbol)
                     OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
                   AND t.table_type = 'BASE TABLE'
                WHERE c.symbol IS NOT NULL AND c.symbol <> ''
                ORDER BY t.table_name
                """, String.class);
    }

    private Outcome process(String table, boolean apply) {
        String quoted = quote(table);
        String column = dateColumn(table);
        if (column == null) {
            System.out.println("  " + table + ": no date column - skipped");
            return Outcome.FAILED;
        }
        String date = "`" + column + "`";

        long before = count(quoted, null);
        long weekendBefore = count(quoted, "DAYOFWEEK(" + date + ") IN (1,7)");
        if (before == 0) {
            System.out.println("  " + table + ": empty - skipped");
            return Outcome.ALREADY_CLEAN;
        }

        // WHAT COUNTS AS "NEEDS REPAIR" -- and it is not "has weekend rows".
        //
        // Correct NSE data DOES contain weekend dates: Muhurat on Diwali,
        // Saturday disaster-recovery sessions, a Budget landing on a Saturday.
        // A repaired HDFCBANK holds seven such dates and 1,455 rows.
        //
        // What separates the two states is not whether weekend rows exist but
        // HOW MANY DISTINCT DATES they fall on. The dry run across this database
        // showed the populations are not close:
        //
        //     transposed        ~160 weekend dates, ~62,500 rows
        //     already correct   under 10 dates,      ~1,000-1,500 rows
        //
        // Roughly a hundredfold gap, so any threshold in between is safe. Using
        // "weekend rows > 0" instead would have marked ~60 already-correct
        // tables for repair and transposed them -- turning a fixable problem
        // into a new one, in the tables that were fine.
        long weekendDays = distinctWeekendDays(quoted, date);
        if (weekendDays <= MAX_PLAUSIBLE_WEEKEND_SESSIONS) {
            System.out.printf("  %-16s clean (%,d rows, %d weekend session(s), %,d rows)%n",
                    table, before, weekendDays, weekendBefore);
            return Outcome.ALREADY_CLEAN;
        }

        if (!apply) {
            long swappable = count(quoted, "DAY(" + date + ") <= 12");
            System.out.printf("  %-16s NEEDS REPAIR: %,d rows, %d weekend dates "
                            + "(%,d rows), %,d would be swapped%n",
                    table, before, weekendDays, weekendBefore, swappable);
            return Outcome.REPAIRED;
        }

        // Everything below runs in ONE transaction per table. A repair that
        // stops halfway leaves a table where some dates are swapped and some are
        // not, which is strictly worse than the corruption it replaces and is
        // undetectable afterwards.
        try {
            jdbc.execute("SET SESSION sql_safe_updates = 0");
            jdbc.execute("START TRANSACTION");

            // 1. The bulk repair.
            jdbc.update("UPDATE " + quoted + " SET " + date + " = " + swapExpression(date)
                    + " WHERE DAY(" + date + ") <= 12");

            // 2. Rescue rows the bulk pass broke. A correct 2020-06-01 (1 June)
            //    and a transposed one (6 January) are identical as values; the
            //    difference only becomes visible after swapping, when one of
            //    them lands on a Saturday. Swap is its own inverse, so undoing
            //    is the same statement.
            jdbc.update("UPDATE " + quoted + " SET " + date + " = " + swapExpression(date)
                    + " WHERE DAYOFWEEK(" + date + ") IN (1,7) AND DAY(" + date + ") <= 12");

            // 3. The same rescue for rows that landed before the series begins.
            //    Weekday landings are invisible to step 2 but just as wrong.
            //    BOUNDED, and the bound is the whole reason this pass is safe.
            //
            //    After pass 1 every repaired row has a day of 1-12, because the
            //    new day IS the old month. So "day <= 12 and before the start"
            //    matches every repaired row in that range, not just the strays
            //    it is meant to catch. If denseStart lands anywhere inside the
            //    series rather than at its beginning, this pass reverts a large
            //    block of correct repairs and puts the future dates back.
            //
            //    That is precisely what happened to JPPOWER: 60,265 weekend
            //    rows before the repair and 60,265 after. Pass 1 fixed them and
            //    pass 3 undid it, and the verification -- correctly -- refused
            //    to commit.
            //
            //    Real strays are a handful of days scattered over a few months.
            //    Anything larger means denseStart is wrong, and the right
            //    response is to leave the data alone rather than act on a
            //    boundary we do not trust.
            LocalDate start = denseStart(quoted, date);
            if (start != null) {
                Long strayDays = jdbc.queryForObject(
                        "SELECT COUNT(DISTINCT DATE(" + date + ")) FROM " + quoted
                                + " WHERE " + date + " < ?", Long.class,
                        Timestamp.valueOf(start.atStartOfDay()));
                if (strayDays != null && strayDays <= MAX_STRAY_DAYS) {
                    jdbc.update("UPDATE " + quoted + " SET " + date + " = " + swapExpression(date)
                                    + " WHERE " + date + " < ? AND DAY(" + date + ") <= 12",
                            Timestamp.valueOf(start.atStartOfDay()));
                } else {
                    System.out.println("  " + table + ": skipping the stray-date pass ("
                            + strayDays + " days before " + start + " is too many to be "
                            + "strays; the series start could not be identified)");
                }
            }

            // 4. Report what is still weekend-dated. NOTHING IS DELETED.
            //
            // An earlier version of this deleted them, on the reasoning that the
            // NSE does not trade at weekends. It does. Muhurat trading on Diwali
            // runs about an hour on whatever day Diwali falls; the exchanges hold
            // disaster-recovery sessions on Saturdays; and a Union Budget landing
            // on a Saturday is a full trading day. Run against HDFCBANK that
            // DELETE destroyed six real sessions -- 14 Nov 2020 and 12 Nov 2023
            // (Muhurat, 60 rows each, an hour), 2 Mar and 18 May 2024 (DR drills,
            // 105 rows, two short windows), 20 Jan 2024 and 1 Feb 2025 (full
            // 375-row sessions).
            //
            // The row counts were the evidence and I read them backwards: 60 and
            // 105 are session LENGTHS, not the partial writes of corrupt data.
            //
            // A repair tool must not destroy rows it cannot classify. These are
            // surfaced for a person to judge instead.
            List<String> weekendDates = jdbc.query(
                    "SELECT DATE(" + date + ") AS d, COUNT(*) AS n FROM " + quoted
                            + " WHERE DAYOFWEEK(" + date + ") IN (1,7) "
                            + "GROUP BY DATE(" + date + ") ORDER BY d",
                    (row, index) -> row.getDate("d").toLocalDate() + " ("
                            + row.getInt("n") + " rows)");

            List<String> problems = verify(quoted, date, before, 0);
            if (!problems.isEmpty()) {
                jdbc.execute("ROLLBACK");
                System.out.println("  " + table + ": ROLLED BACK");
                problems.forEach(problem -> System.out.println("      " + problem));
                return Outcome.FAILED;
            }

            jdbc.execute("COMMIT");
            System.out.printf("  %-16s repaired (%,d rows, %,d weekend-dated before, %d after)%n",
                    table, before, weekendBefore, weekendDates.size());
            if (!weekendDates.isEmpty()) {
                System.out.println("      weekend dates remaining - CHECK, do not assume corrupt:");
                weekendDates.forEach(entry -> System.out.println("        " + entry));
                System.out.println("      ~60 rows suggests Muhurat, ~105 a disaster-recovery "
                        + "session, 375 a full day such as a Budget Saturday.");
            }
            return Outcome.REPAIRED;

        } catch (RuntimeException error) {
            try { jdbc.execute("ROLLBACK"); } catch (RuntimeException ignored) { }
            throw error;
        } finally {
            try { jdbc.execute("SET SESSION sql_safe_updates = 1"); } catch (RuntimeException ignored) { }
        }
    }

    /**
     * Swap month and day, keeping the year and the time of day.
     *
     * Built from the parts rather than with arithmetic so the intent is legible
     * in the SQL itself: the new month is the old DAY, the new day is the old
     * MONTH.
     */
    private String swapExpression(String date) {
        return "STR_TO_DATE(CONCAT(YEAR(" + date + "), '-', DAY(" + date + "), '-', "
                + "MONTH(" + date + "), ' ', TIME(" + date + ")), '%Y-%m-%d %H:%i:%s')";
    }

    /**
     * The first date from which the series runs continuously.
     *
     * Defined as the earliest date having at least DENSE_WINDOW_MINIMUM trading
     * days within the following DENSE_WINDOW_DAYS. A handful of strays scattered
     * across three months cannot satisfy that; a real series start always does.
     *
     * Deliberately not "the earliest date": that is the value the corruption
     * moved, and using it would anchor the repair to the thing being repaired.
     */
    private LocalDate denseStart(String quoted, String date) {
        List<LocalDate> days = jdbc.query(
                "SELECT DISTINCT DATE(" + date + ") AS d FROM " + quoted + " ORDER BY d",
                (row, index) -> row.getDate("d").toLocalDate());
        if (days.size() < DENSE_WINDOW_MINIMUM) return null;

        TreeSet<LocalDate> ordered = new TreeSet<>(days);
        for (LocalDate candidate : days) {
            LocalDate limit = candidate.plusDays(DENSE_WINDOW_DAYS);
            if (ordered.subSet(candidate, limit).size() >= DENSE_WINDOW_MINIMUM) {
                return candidate;
            }
        }
        return null;
    }

    /**
     * Refuse to commit a repair that cannot be shown to have worked.
     *
     * Three independent checks, because each catches something the others miss:
     * a row count guards against losing data, the weekend count against the
     * original corruption, and the per-year day count against dates moving into
     * a year where they do not belong -- which is invisible to the other two,
     * since a wrong date can be a perfectly ordinary Tuesday.
     */
    private List<String> verify(String quoted, String date, long before, int deleted) {
        List<String> problems = new ArrayList<>();

        long after = count(quoted, null);
        if (after != before - deleted) {
            problems.add("row count " + after + ", expected " + (before - deleted));
        }

        // NOT "weekend rows must be zero". The NSE trades some weekends --
        // Muhurat on Diwali, Saturday disaster-recovery sessions, a Budget that
        // falls on a Saturday -- so zero is not a property of correct data, and
        // demanding it would roll back every table that legitimately holds one.
        //
        // What IS suspicious is VOLUME. Real weekend sessions are a handful of
        // days across six years. Thousands of weekend rows means dates are still
        // transposed; a few hundred means the exchange opened on a Saturday.
        long weekend = count(quoted, "DAYOFWEEK(" + date + ") IN (1,7)");
        long weekendDays = distinctWeekendDays(quoted, date);
        if (weekendDays > MAX_PLAUSIBLE_WEEKEND_SESSIONS) {
            problems.add(weekendDays + " distinct weekend dates (" + weekend + " rows) - "
                    + "more than the exchange plausibly holds; dates are still transposed");
        }

        long future = count(quoted, date + " > NOW()");
        if (future != 0) {
            problems.add(future + " rows still dated in the future");
        }

        // Partial years at each end are legitimate -- a listing, or a series
        // that stops mid-year -- so only years bounded by data on both sides are
        // held to the calendar.
        Map<Integer, Integer> perYear = new TreeMap<>();
        jdbc.query("SELECT YEAR(" + date + ") AS y, COUNT(DISTINCT DATE(" + date + ")) AS d "
                        + "FROM " + quoted + " GROUP BY YEAR(" + date + ")",
                row -> { perYear.put(row.getInt("y"), row.getInt("d")); });
        if (perYear.size() > 2) {
            List<Integer> years = new ArrayList<>(perYear.keySet());
            for (int index = 1; index < years.size() - 1; index++) {
                int year = years.get(index);
                int days = perYear.get(year);
                // ONLY the upper bound is a failure.
                //
                // A year with too MANY trading days means dates moved into a
                // year they do not belong in -- impossible for real data, and
                // exactly what this check exists to catch.
                //
                // A year with too FEW means days are missing, which says
                // nothing about whether the dates present are correct.
                // Downloads get interrupted; Sharekhan serves ten days of
                // intraday at a time and gaps are ordinary. FORCEMOT (201 days
                // in 2023) and IRFC (229 in 2021) were rolled back on this
                // alone, discarding a repair that was probably fine because the
                // history behind it was incomplete. Those are different
                // problems and only one of them belongs here.
                if (days > MAX_TRADING_DAYS_PER_YEAR) {
                    problems.add(year + " has " + days + " trading days, more than a year "
                            + "contains - dates have moved into the wrong year");
                }
                if (days < MIN_TRADING_DAYS_PER_YEAR) {
                    System.out.printf("      note: %d has only %d trading days - "
                            + "incomplete history, not a repair failure%n", year, days);
                }
            }
        }
        return problems;
    }

    /**
     * How many weekend sessions a correct table may hold over six years.
     *
     * Muhurat lands on a weekend perhaps twice in six years, the exchanges run
     * one or two Saturday disaster-recovery drills a year, and a Budget falls on
     * a Saturday occasionally. Twenty is generous. Hundreds means the dates are
     * still wrong.
     */
    private static final int MAX_PLAUSIBLE_WEEKEND_SESSIONS = 20;

    private long distinctWeekendDays(String quoted, String date) {
        Long value = jdbc.queryForObject("SELECT COUNT(DISTINCT DATE(" + date + ")) FROM "
                + quoted + " WHERE DAYOFWEEK(" + date + ") IN (1,7)", Long.class);
        return value == null ? 0 : value;
    }

    private long count(String quoted, String where) {
        String sql = "SELECT COUNT(*) FROM " + quoted + (where == null ? "" : " WHERE " + where);
        Long value = jdbc.queryForObject(sql, Long.class);
        return value == null ? 0 : value;
    }

    /**
     * The table's real timestamp column.
     *
     * These tables were created by more than one tool over the years and do not
     * agree on a name. Resolving is the difference between repairing the
     * database and repairing the subset that happens to use one spelling.
     */
    private String dateColumn(String table) {
        List<String> columns = jdbc.queryForList(
                "SELECT column_name FROM information_schema.columns "
                        + "WHERE table_schema = DATABASE() AND table_name = ? "
                        + "AND data_type IN ('datetime','timestamp')",
                String.class, table);
        for (String candidate : new String[]{"date", "record_date", "timestamp"}) {
            for (String actual : columns) {
                if (actual.equalsIgnoreCase(candidate)) return actual;
            }
        }
        return columns.isEmpty() ? null : columns.get(0);
    }

    /**
     * Backtick-quote a table name, rejecting anything that could escape it.
     *
     * Hyphens are allowed: `bajaj-auto` and `nam-india` are real tables here,
     * named from NSE symbols that contain one. A guard permitting only letters
     * and underscores silently dropped both from an earlier scan that then
     * reported success.
     */
    private String quote(String table) {
        if (!table.matches("[A-Za-z0-9_$.\\-]{1,64}")) {
            throw new IllegalArgumentException("unsafe table name: " + table);
        }
        return "`" + table + "`";
    }

    /** Whether a date is a day the NSE could have traded. Weekends only; the
     *  holiday calendar is not needed, since a holiday shows up as an absent
     *  date rather than a wrong one. */
    static boolean tradingWeekday(LocalDate date) {
        DayOfWeek day = date.getDayOfWeek();
        return day != DayOfWeek.SATURDAY && day != DayOfWeek.SUNDAY;
    }

    /** Rows expected in a full session, exposed for tests. */
    static int fullSessionRows() { return FULL_SESSION_ROWS; }

    /** Month of a date, for tests that reason about the transposition. */
    static YearMonth monthOf(LocalDate date) { return YearMonth.from(date); }

    /** Summary of one table, for callers that want the numbers rather than the log. */
    public Map<String, Object> inspect(String table) {
        String quoted = quote(table);
        String column = dateColumn(table);
        String date = "`" + column + "`";
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("table", table);
        out.put("dateColumn", column);
        out.put("rows", count(quoted, null));
        out.put("weekendRows", count(quoted, "DAYOFWEEK(" + date + ") IN (1,7)"));
        out.put("futureRows", count(quoted, date + " > NOW()"));
        out.put("swappableRows", count(quoted, "DAY(" + date + ") <= 12"));
        return out;
    }
}
