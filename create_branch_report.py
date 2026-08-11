from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.section import WD_SECTION

OUT = r"D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\Branch_A_B_Technical_Report.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
NAVY = "0B2545"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"

def set_font(run, size=None, color=None, bold=None, italic=None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    if size: run.font.size = Pt(size)
    if color: run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None: run.bold = bold
    if italic is not None: run.italic = italic

def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)

def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(v)); node.set(qn("w:type"), "dxa")

def set_table_widths(table, widths):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def text(cell, value, bold=False, color=None, size=10):
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(value)
    set_font(r, size=size, color=color, bold=bold)

def add_para(doc, value, bold_lead=None):
    p = doc.add_paragraph(style="Normal")
    if bold_lead and value.startswith(bold_lead):
        r = p.add_run(bold_lead); set_font(r, bold=True)
        r = p.add_run(value[len(bold_lead):]); set_font(r)
    else:
        r = p.add_run(value); set_font(r)
    return p

def add_bullet(doc, value):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.167
    r = p.add_run(value); set_font(r)

def add_heading(doc, value, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(value); set_font(r, size={1:16,2:13,3:12}[level], color=BLUE if level < 3 else DARK_BLUE, bold=True)
    return p

doc = Document()
sec = doc.sections[0]
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
sec.header_distance = sec.footer_distance = Inches(0.492)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Calibri"; normal.font.size = Pt(11)
normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.10
for lvl, size, before, after, color in [(1,16,16,8,BLUE),(2,13,12,6,BLUE),(3,12,8,4,DARK_BLUE)]:
    s=styles[f"Heading {lvl}"]
    s.font.name="Calibri"; s.font.size=Pt(size); s.font.color.rgb=RGBColor.from_string(color)
    s.font.bold=True; s.paragraph_format.space_before=Pt(before); s.paragraph_format.space_after=Pt(after)

# Header and footer
header = sec.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r=header.add_run("Stock Prediction System | Technical Report")
set_font(r, size=8.5, color="666666")
footer=sec.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=footer.add_run("Confidential technical overview")
set_font(r, size=8.5, color="666666", italic=True)

# Title block (memo masthead)
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(4)
r=p.add_run("TECHNICAL REPORT"); set_font(r, size=10, color=BLUE, bold=True)
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(6)
r=p.add_run("Branch A and Branch B Forecasting Systems"); set_font(r, size=23, color=NAVY, bold=True)
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(14)
r=p.add_run("Architecture, algorithms, data engineering, and evaluation approach"); set_font(r, size=12, color="555555")

meta=doc.add_table(rows=3, cols=2)
set_table_widths(meta,[1.25,5.25])
for i,(k,v) in enumerate([("Purpose","Technical overview for stakeholder sharing"),("System","Stock Prediction System"),("Date","5 August 2026")]):
    shade(meta.cell(i,0),LIGHT_GRAY); text(meta.cell(i,0),k,bold=True,color=NAVY); text(meta.cell(i,1),v)

add_heading(doc,"Executive Summary")
add_para(doc,"The project has two complementary machine-learning branches for minute-level Indian market data. Branch A is a tactical classifier for short-term direction. Branch B is a strategic forecasting model that produces a future price range. Both are designed to reduce common time-series errors such as data leakage, random data splitting, and session-boundary contamination.")

overview=doc.add_table(rows=1, cols=4)
set_table_widths(overview,[1.2,1.7,1.7,1.9])
for cell,label in zip(overview.rows[0].cells,["Branch","Primary use","Model","Output"]):
    shade(cell,LIGHT_BLUE); text(cell,label,bold=True,color=NAVY)
for row in [("A","Short-term tactical signal","GAF-CNN","UP / DOWN / NO_TRADE"),("B","Strategic range forecast","Temporal Fusion Transformer","10th / 50th / 90th quantiles")]:
    cells=overview.add_row().cells
    for c,v in zip(cells,row): text(c,v)

add_heading(doc,"1. Branch A: Tactical Direction Classification")
add_para(doc,"Branch A converts a completed window of one-minute closing prices into image-like representations and classifies the likely short-term direction.")
add_heading(doc,"Objective",2)
add_bullet(doc,"Default context: 60 completed one-minute candles (one hour).")
add_bullet(doc,"Default horizon: direction of the close 15 minutes ahead.")
add_bullet(doc,"Three classes: UP, DOWN, and NO_TRADE. NO_TRADE covers moves below a configurable threshold, which should include expected transaction costs and slippage.")

add_heading(doc,"Algorithm and Processing Flow",2)
flow=doc.add_table(rows=5,cols=2); set_table_widths(flow,[1.65,4.85])
steps=[("1. Validate","Accept only positive, completed, strictly time-ordered candles."),("2. Transform","Calculate log returns from the closing-price window."),("3. Encode","Normalize the individual window to [-1, 1] and create GASF and GADF matrices."),("4. Learn","Send the two-channel 60 x 60 representation to a convolutional neural network."),("5. Classify","Use Softmax to return probabilities for DOWN, NO_TRADE, and UP.")]
for i,(a,b) in enumerate(steps):
    shade(flow.cell(i,0),LIGHT_GRAY); text(flow.cell(i,0),a,bold=True,color=NAVY); text(flow.cell(i,1),b)

add_heading(doc,"Model Architecture",2)
add_bullet(doc,"CNN with three convolutional stages: 16, 32, and 64 filters.")
add_bullet(doc,"ReLU activations, batch normalization, max pooling, global/adaptive average pooling, and dropout.")
add_bullet(doc,"Three-class Softmax output trained using sparse categorical cross-entropy and the Adam optimizer.")
add_bullet(doc,"A contextual TensorFlow variant additionally embeds symbol, exchange, sector, industry, sub-industry, asset type, market-cap bucket, and index memberships.")

add_heading(doc,"Technology Stack",2)
add_para(doc,"Python 3.12, PyTorch, TensorFlow/Keras, NumPy, Pandas, FastAPI, Uvicorn, MySQL Connector, TFRecord, CUDA, and mixed-precision GPU training.")

add_heading(doc,"2. Branch B: Strategic Multi-Horizon Forecasting")
add_para(doc,"Branch B forecasts a distribution of future close prices instead of making a single directional classification. It is designed for richer, risk-aware planning with company, market, calendar, and event context.")
add_heading(doc,"Objective",2)
add_bullet(doc,"Default encoder context: 240 one-minute candles (four hours).")
add_bullet(doc,"Default forecast horizon: 60 minutes (one hour).")
add_bullet(doc,"Output quantiles: 0.1, 0.5, and 0.9, representing lower, median, and upper price expectations.")

add_heading(doc,"Core Algorithm: Temporal Fusion Transformer",2)
add_para(doc,"Branch B uses PyTorch Forecasting's Temporal Fusion Transformer (TFT). The model combines sequence learning and attention to identify the most useful time-varying and static features for a particular forecast.")
add_bullet(doc,"LSTM sequence processing for historical temporal patterns.")
add_bullet(doc,"Interpretable multi-head attention for identifying relevant time steps.")
add_bullet(doc,"Variable Selection Networks to weigh input features.")
add_bullet(doc,"Gated Residual Networks and Gated Linear Units for controlled information flow.")
add_bullet(doc,"Pinball (quantile) loss for interval prediction rather than a single-point estimate.")

add_heading(doc,"Features and Data Sources",2)
features=doc.add_table(rows=1,cols=2); set_table_widths(features,[2.0,4.5])
for c,h in zip(features.rows[0].cells,["Feature group","Examples"]): shade(c,LIGHT_BLUE); text(c,h,bold=True,color=NAVY)
for a,b in [("Market series","Minute-level date, open, high, low, close, and volume."),("Company context","Company, sector, industry, exchange, and other static metadata."),("Session context","Trading date, session boundaries, and minutes remaining to close."),("Macro context","Previous-day India VIX close and RBI Monetary Policy Committee calendar features."),("Event context","Lagged GDELT company-event count, Goldstein score, and news-tone metrics.")]:
    cells=features.add_row().cells; text(cells[0],a,bold=True,color=NAVY); text(cells[1],b)

add_heading(doc,"Large-Scale Data Engineering",2)
add_bullet(doc,"Canonical Parquet data with PyArrow streaming scanners; the complete corpus is not loaded into memory at once.")
add_bullet(doc,"Each series is isolated by company and trading date, preventing encoder and forecast windows from crossing an NSE session close.")
add_bullet(doc,"Validation rejects missing, duplicated, out-of-order, invalid, and future-dated market records.")
add_bullet(doc,"Data is split chronologically into 70% training, 15% validation, and 15% test data.")
add_bullet(doc,"Sharded building and training enable processing of a corpus of approximately 529 symbols and hundreds of millions of minute rows.")
add_bullet(doc,"Atomic partial-file writes, checkpoints, and progress manifests allow interrupted jobs to resume safely.")

add_heading(doc,"Training and Evaluation",2)
add_para(doc,"Branch B supports mixed-precision GPU training, gradient accumulation, early stopping, checkpoints, MLflow experiment logging, and Optuna hyperparameter tuning. Tunable parameters include hidden size, attention-head count, dropout, and learning rate.")
add_para(doc,"Evaluation reports median MAE, RMSE, 80% interval coverage/calibration, and a carry-forward persistence baseline. The model also produces variable-importance and attention artifacts to support interpretation.")

add_heading(doc,"3. Comparison and Recommended Use")
compare=doc.add_table(rows=1,cols=3); set_table_widths(compare,[1.5,2.5,2.5])
for c,h in zip(compare.rows[0].cells,["Area","Branch A","Branch B"]): shade(c,LIGHT_BLUE); text(c,h,bold=True,color=NAVY)
for a,b,c in [("Use case","Fast tactical filtering","Risk-aware price-range forecasting"),("Input form","GASF/GADF images from returns","Sequential time-series with covariates"),("Primary model","Convolutional neural network","Temporal Fusion Transformer"),("Default context","60 minutes","240 minutes"),("Default horizon","15 minutes","60 minutes"),("Output","Three direction classes","Lower, median, and upper price ranges"),("Interpretability","Pattern-based classification; optional contextual embeddings","Attention and variable-importance outputs")]:
    cells=compare.add_row().cells; text(cells[0],a,bold=True,color=NAVY); text(cells[1],b); text(cells[2],c)

add_heading(doc,"4. Controls and Limitations")
add_bullet(doc,"Both branches use completed candles, chronological splits, and label/feature rules intended to prevent look-ahead bias.")
add_bullet(doc,"VIX and GDELT features are lagged by a full day so that a forecast does not use information unavailable during the market session.")
add_bullet(doc,"Current GDELT event coverage is limited: real event files are presently available for RELIANCE and TCS, while other symbols receive neutral defaults until coverage expands.")
add_bullet(doc,"Model metrics are research-validation metrics, not proof of profitable trading performance. Final validation should include transaction costs, slippage, walk-forward tests, and out-of-sample paper trading.")

add_heading(doc,"Conclusion")
add_para(doc,"Branch A and Branch B are complementary rather than competing systems. Branch A provides a compact short-horizon directional signal, while Branch B provides a more detailed forecast range with broader contextual inputs. Together, they establish a technically sound research platform for real-time market monitoring and disciplined forecasting experiments.")

doc.core_properties.title = "Branch A and Branch B Forecasting Systems"
doc.core_properties.subject = "Technical report"
doc.core_properties.author = "Stock Prediction System"
doc.save(OUT)
print(OUT)
