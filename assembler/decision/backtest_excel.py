"""Excel workbook for the zero-cost October backtest (backtest_oct_nocost).

    python -m assembler.decision.backtest_excel [artifacts/backtest_oct_nocost]

Sheets: Summary, Daily (with chart), Accuracy, Notes, Trades. Totals are formulas over the Trades
sheet; open it once in Excel (or recalculate) to fill in their values.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ART = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "artifacts" / "backtest_oct_nocost"
OUTFILE = ART / "October_2026_Rs1lakh_no_costs.xlsx"
trades = pd.read_csv(ART / "trades.csv", parse_dates=["entry", "exit"])
summ = json.loads((ART / "summary.json").read_text())
H = ["5m", "15m", "45m"]
LABEL = {"5m": "Intraday 5 min", "15m": "Intraday 15 min", "45m": "Intraday 45 min"}

F = "Arial"
base = Font(name=F, size=10)
bold = Font(name=F, size=10, bold=True)
title = Font(name=F, size=14, bold=True)
blue = Font(name=F, size=10, color="0000FF")
head_fill = PatternFill("solid", start_color="1F3864")
head_font = Font(name=F, size=10, bold=True, color="FFFFFF")
yellow = PatternFill("solid", start_color="FFFF00")
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
RS = '"₹"#,##0;[Red]-"₹"#,##0;"-"'
RS2 = '"₹"#,##0.00;[Red]-"₹"#,##0.00;"-"'
PCT = '0.0%;[Red]-0.0%;"-"'
PCT2 = '0.00%;[Red]-0.00%;"-"'
INT = '#,##0;-#,##0;"-"'

wb = Workbook()


def header(ws, row, names, widths=None):
    for i, n in enumerate(names, 1):
        c = ws.cell(row=row, column=i, value=n)
        c.font, c.fill, c.border = head_font, head_fill, box
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w


# ---------------------------------------------------------------- Trades
tr = wb.active
tr.title = "Trades"
cols = ["Prediction", "Day", "Symbol", "Entry time", "Exit time", "Exit reason", "Shares", "Entry price (₹)",
        "Exit price (₹)", "Amount invested (₹)", "Profit / loss (₹)", "Return"]
header(tr, 1, cols, [14, 11, 14, 17, 17, 12, 8, 14, 14, 16, 15, 9])
trades = trades.sort_values(["prediction", "entry", "symbol"], key=lambda s: s.map({h: i for i, h in enumerate(H)}) if s.name == "prediction" else s)
REASON = {"time": "End of window", "stop": "Stop-loss", "target": "Target", "session_end": "Session end"}
for r, t in enumerate(trades.itertuples(index=False), 2):
    tr.cell(row=r, column=1, value=t.prediction)
    tr.cell(row=r, column=2, value=t.entry.normalize().to_pydatetime()).number_format = "dd-mmm-yy"
    tr.cell(row=r, column=3, value=t.symbol)
    tr.cell(row=r, column=4, value=t.entry.to_pydatetime()).number_format = "dd-mmm hh:mm"
    tr.cell(row=r, column=5, value=t.exit.to_pydatetime()).number_format = "dd-mmm hh:mm"
    tr.cell(row=r, column=6, value=REASON.get(t.why, t.why))
    tr.cell(row=r, column=7, value=int(t.shares)).number_format = INT
    tr.cell(row=r, column=8, value=float(t.entry_px)).number_format = RS2
    tr.cell(row=r, column=9, value=float(t.exit_px)).number_format = RS2
    tr.cell(row=r, column=10, value=f"=G{r}*H{r}").number_format = RS2
    tr.cell(row=r, column=11, value=f"=G{r}*(I{r}-H{r})-G{r}*(H{r}+I{r})*Summary!$C$6/2").number_format = RS2
    tr.cell(row=r, column=12, value=f"=IF(J{r}=0,0,K{r}/J{r})").number_format = PCT2
    for c in range(1, 13):
        tr.cell(row=r, column=c).font = base
LAST = len(trades) + 1
tr.freeze_panes = "A2"
tr.auto_filter.ref = f"A1:L{LAST}"
tr["K1"].comment = Comment("Profit = shares x (exit - entry), minus the trading cost set on the Summary sheet "
                           "(0 % in this test).", "StockPulse")

rng = lambda col: f"Trades!${col}$2:${col}${LAST}"

# ---------------------------------------------------------------- Summary
sm = wb.create_sheet("Summary", 0)
sm.column_dimensions["A"].width = 3
sm["B2"] = "Following the app's intraday predictions with ₹1 lakh — October 2026, no trading costs"
sm["B2"].font = title
sm["B3"] = "Trading days 5 – 19 Oct 2026 (11 days, 499 stocks). The app's suggested buys, replayed bar by bar with the deployed models."
sm["B3"].font = Font(name=F, size=10, italic=True)
sm["B5"], sm["C5"] = "Starting fund (₹)", 100000
sm["B6"], sm["C6"] = "Trading cost per round trip", 0
for c in ("B5", "B6"):
    sm[c].font = bold
sm["C5"].number_format, sm["C6"].number_format = RS, PCT2
for c in ("C5", "C6"):
    sm[c].font, sm[c].fill, sm[c].border = blue, yellow, box
sm["D5"] = "Input (owner's choice: ₹1 lakh)"
sm["D6"] = "Input (owner's choice: costs removed). Real costs are about 0.10 % — see Notes."
for c in ("D5", "D6"):
    sm[c].font = Font(name=F, size=9, italic=True, color="595959")

hdr = ["", "Prediction", "Trades", "Winning trades", "Win rate", "Total profit / loss", "Final value", "Return",
       "Target hit", "Stop-loss hit", "End of window", "Worst drop", "UP calls right", "Chance (any stock up)", "Edge"]
for i, n in enumerate(hdr[1:], 2):
    c = sm.cell(row=8, column=i, value=n)
    c.font, c.fill, c.border = head_font, head_fill, box
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
sm.row_dimensions[8].height = 30
for i, w in enumerate([3, 18, 9, 11, 9, 16, 14, 9, 10, 11, 12, 11, 12, 13, 9], 1):
    sm.column_dimensions[get_column_letter(i)].width = w
for k, h in enumerate(H):
    r = 9 + k
    a, acc = summ[h]["account"], summ[h]["accuracy"]
    vals = {
        2: LABEL[h],
        3: f'=COUNTIFS({rng("A")},"{h}")',
        4: f'=COUNTIFS({rng("A")},"{h}",{rng("K")},">0")',
        5: f"=IF(C{r}=0,0,D{r}/C{r})",
        6: f'=SUMIFS({rng("K")},{rng("A")},"{h}")',
        7: f"=$C$5+F{r}",
        8: f"=F{r}/$C$5",
        9: f'=COUNTIFS({rng("A")},"{h}",{rng("F")},"Target")',
        10: f'=COUNTIFS({rng("A")},"{h}",{rng("F")},"Stop-loss")',
        11: f'=COUNTIFS({rng("A")},"{h}",{rng("F")},"End of window")',
        12: round(a["max_drawdown"], 4),
        13: round(acc["up_accuracy"], 4),
        14: round(acc["base_rate_up"], 4),
        15: f"=M{r}-N{r}",
    }
    fmt = {3: INT, 4: INT, 5: PCT, 6: RS, 7: RS, 8: PCT, 9: INT, 10: INT, 11: INT, 12: PCT, 13: PCT, 14: PCT, 15: PCT}
    for c, v in vals.items():
        cell = sm.cell(row=r, column=c, value=v)
        cell.font = blue if c in (12, 13, 14) else (bold if c in (2, 7) else base)
        cell.border = box
        if c in fmt:
            cell.number_format = fmt[c]
sm["L8"].comment = Comment("Largest fall from a previous high of the account, from the simulation "
                           "(artifacts/backtest_oct_nocost/summary.json).", "StockPulse")
sm["M8"].comment = Comment("Of every time the app said UP (confidence >= 55 %), how often the price was higher at "
                           "the end of the window. Computed over all stocks and bars (summary.json).", "StockPulse")
sm["N8"].comment = Comment("How often ANY stock's price was higher at the end of the same windows -- what "
                           "guessing would score.", "StockPulse")

sm["B13"] = "Blue numbers come from the simulation (summary.json); black numbers are formulas over the Trades sheet."
sm["B14"] = ("Changing the cost cell above recalculates every trade's profit; it does not re-run the simulation, "
             "so with costs the totals are an approximation (the exact 0.10 % run ended at ₹55,349 for 5 min).")
for c in ("B13", "B14"):
    sm[c].font = Font(name=F, size=9, italic=True, color="595959")

sm["B16"] = "In plain words"
sm["B16"].font = bold
lines = [
    "• Without costs, following the 5-minute predictions grew ₹1 lakh to about ₹1.23 lakh in 11 trading days.",
    "• The 15-minute predictions roughly broke even; the 45-minute ones lost a little.",
    "• With real trading costs (about 0.10 % per buy + sell) the same 5-minute trades lose money: each trade earns",
    "   only a few hundredths of a percent before costs, and there are about 1,250 trades a day.",
    "• So the predictions have real skill, but not enough to pay for trading this often.",
]
for i, t in enumerate(lines):
    sm.cell(row=17 + i, column=2, value=t).font = base

# ---------------------------------------------------------------- Daily
dy = wb.create_sheet("Daily", 1)
days = sorted(trades["entry"].dt.normalize().unique())
hdr = ["Day", "Stocks"] + [f"{LABEL[h]}: profit" for h in H] + [f"{LABEL[h]}: account" for h in H]
header(dy, 1, hdr, [12, 8, 16, 16, 16, 16, 16, 16])
dy.row_dimensions[1].height = 30
dy.cell(row=2, column=1, value="Start").font = bold
for j in range(3):
    c = dy.cell(row=2, column=6 + j, value="=Summary!$C$5")
    c.number_format, c.font = RS, base
stocks = summ["5m"]["stocks_per_day"]
for i, d in enumerate(days):
    r = 3 + i
    dts = pd.Timestamp(d)
    dy.cell(row=r, column=1, value=dts.to_pydatetime()).number_format = "dd-mmm-yy"
    dy.cell(row=r, column=2, value=stocks.get(str(dts.date())))
    for j, h in enumerate(H):
        p = dy.cell(row=r, column=3 + j, value=f'=SUMIFS({rng("K")},{rng("A")},"{h}",{rng("B")},$A{r})')
        p.number_format = RS
        col_p, col_a = get_column_letter(3 + j), get_column_letter(6 + j)
        acc = dy.cell(row=r, column=6 + j, value=f"={col_a}{r - 1}+{col_p}{r}")
        acc.number_format = RS
    for c in range(1, 9):
        dy.cell(row=r, column=c).font = base
        dy.cell(row=r, column=c).border = box
end = 2 + len(days)
tot = end + 1
dy.cell(row=tot, column=1, value="Total").font = bold
for j in range(3):
    col = get_column_letter(3 + j)
    c = dy.cell(row=tot, column=3 + j, value=f"=SUM({col}3:{col}{end})")
    c.number_format, c.font = RS, bold
    dy.cell(row=tot, column=6 + j, value=f"={get_column_letter(6 + j)}{end}").number_format = RS
    dy.cell(row=tot, column=6 + j).font = bold
dy.cell(row=tot + 1, column=1, value="Days in profit").font = bold
for j in range(3):
    col = get_column_letter(3 + j)
    c = dy.cell(row=tot + 1, column=3 + j, value=f'=COUNTIF({col}3:{col}{end},">0")&" of "&COUNT({col}3:{col}{end})')
    c.font = base
dy.freeze_panes = "B2"
ch = LineChart()
ch.title = "₹1 lakh account, end of each day (no trading costs)"
ch.y_axis.title = "Account value (₹)"
ch.y_axis.numFmt = '"₹"#,##0'
ch.height, ch.width = 8, 18
ch.add_data(Reference(dy, min_col=6, max_col=8, min_row=1, max_row=end), titles_from_data=True)
ch.set_categories(Reference(dy, min_col=1, min_row=2, max_row=end))
dy.add_chart(ch, f"A{tot + 4}")

# ---------------------------------------------------------------- Accuracy
ac = wb.create_sheet("Accuracy", 2)
header(ac, 1, ["Measure"] + [LABEL[h] for h in H], [46, 16, 16, 16])
rows = [
    ("Answers checked (every stock, every bar)", "answers", INT),
    ("Times the app said UP", "up_calls", INT),
    ("UP was right (price higher at end of window)", "up_accuracy", PCT),
    ("Chance: any stock's price was higher", "base_rate_up", PCT),
    ("Times the app said DOWN", "down_calls", INT),
    ("DOWN was right (price lower)", "down_accuracy", PCT),
    ("Chance: any stock's price was lower", "base_rate_down", PCT),
    ("Times the app said NEUTRAL (not scored)", "neutral", INT),
    ("Window ended at exactly the same price", "unchanged_share", PCT),
]
for i, (label, key, fmt) in enumerate(rows, 2):
    ac.cell(row=i, column=1, value=label).font = base
    for j, h in enumerate(H):
        v = summ[h]["accuracy"][key]
        c = ac.cell(row=i, column=2 + j, value=v if v is not None else "-")
        c.number_format, c.font, c.border = fmt, blue, box
r0 = len(rows) + 3
ac.cell(row=r0, column=1, value="UP calls right, by the app's confidence").font = bold
for k, band in enumerate(["0.55-0.60", "0.60-0.65", "0.65-1.00"]):
    lbl = {"0.55-0.60": "55 – 60 % confident", "0.60-0.65": "60 – 65 % confident", "0.65-1.00": "over 65 % confident"}[band]
    ac.cell(row=r0 + 1 + 2 * k, column=1, value=f"{lbl}: calls").font = base
    ac.cell(row=r0 + 2 + 2 * k, column=1, value=f"{lbl}: right").font = base
    for j, h in enumerate(H):
        b = summ[h]["accuracy"]["by_confidence"][band]
        c1 = ac.cell(row=r0 + 1 + 2 * k, column=2 + j, value=b["calls"])
        c2 = ac.cell(row=r0 + 2 + 2 * k, column=2 + j, value=b["accuracy"] if b["accuracy"] is not None else "-")
        c1.number_format, c2.number_format = INT, PCT
        for c in (c1, c2):
            c.font, c.border = blue, box
ac.cell(row=r0 + 8, column=1, value="All values computed by assembler/decision/backtest_oct_nocost.py (summary.json).").font = Font(name=F, size=9, italic=True, color="595959")

# ---------------------------------------------------------------- Notes
nt = wb.create_sheet("Notes", 3)
nt.column_dimensions["A"].width = 120
notes = [
    ("How this test was done", True),
    ("• Period: 5 – 19 Oct 2026, 11 trading days (no data was recorded on 1 Oct; 2 Oct was a market holiday). 499 stocks every day.", False),
    ("• Models: the app's deployed intraday models, exactly as saved (checked by checksum). They were trained only on data up to 24 Sep 2026, so October is new to them.", False),
    ("• For every stock and every bar, the answer the app would have shown was rebuilt with the live app's own code, using only data available at that moment.", False),
    ("• A buy is taken when the app says UP with at least 55 % confidence and the window ends before the market closes.", False),
    ("• Size: the app's Fuzzy Logic controller decides what fraction of the account to use (at most 10 % in one stock, at most 1 % of the account at risk); whole shares only; at most 20 positions; one position per stock; highest confidence first; never more than the free cash.", False),
    ("• Entry at the bar's closing price. Exit at the stop-loss or target if a later bar touches it (if both in one bar: the stop, the worse case), otherwise at the closing price at the end of the window. Nothing is held overnight.", False),
    ("• Stop-loss = 1 x and target = 1.5 x the stock's typical move over the window.", False),
    ("", False),
    ("Important", True),
    ("• Trading costs are set to ZERO at the owner's request. Real costs (brokerage, STT, exchange fees, stamp duty, GST, slippage) are about 0.10 % per buy + sell.", False),
    ("• With 0.10 % costs, the same test ended at ₹55,349 (5 min), ₹84,754 (15 min) and ₹97,267 (45 min) — see BACKTEST_OCT_2026_RESULT.md.", False),
    ("• This is a paper test on past prices; slippage, partial fills and order delays are not modelled. Not investment advice.", False),
    ("", False),
    ("Sheets", True),
    ("• Summary — the result for each prediction. Trades — every trade. Daily — profit and account value per day, with a chart. Accuracy — how often UP / DOWN calls were right.", False),
    ("• Source files: assembler/artifacts/backtest_oct_nocost/ (trades.csv, summary.json).", False),
]
for i, (t, b) in enumerate(notes, 1):
    c = nt.cell(row=i, column=1, value=t)
    c.font = bold if b else base
    c.alignment = Alignment(wrap_text=True, vertical="top")

for ws in wb.worksheets:
    ws.sheet_view.showGridLines = ws.title in ("Trades",)
wb.save(OUTFILE)
print(OUTFILE)
