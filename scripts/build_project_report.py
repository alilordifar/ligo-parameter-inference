"""Build the DSC 207 final project report PDF.

Usage:
    python scripts/build_project_report.py
    python scripts/build_project_report.py --output output/pdf/custom_name.pdf

The report is intentionally generated from a compact set of audited numerical
results recorded in the executed project notebooks. Update the constants in
this file when the dataset or modeling results change.

Recommended runtime (bundled Codex PDF dependencies):
    /Users/noahfonck/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "pdf" / "ligo_parameter_inference_project_report.pdf"

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#2463A9")
ORANGE = colors.HexColor("#D55E00")
GREEN = colors.HexColor("#2A7F62")
RED = colors.HexColor("#A23B2A")
INK = colors.HexColor("#253442")
MUTED = colors.HexColor("#52606D")
GRID = colors.HexColor("#CBD5E1")
LIGHT = colors.HexColor("#F5F7FA")
PALE_BLUE = colors.HexColor("#EAF1F8")
PALE_ORANGE = colors.HexColor("#FBEDE7")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D6DEE8"))
    canvas.line(0.52 * inch, 0.42 * inch, 7.98 * inch, 0.42 * inch)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.55 * inch, 0.24 * inch, "DSC 207 Final Project | LIGO Parameter Inference")
    if doc.page <= 5:
        page_label = f"Body page {doc.page} of 5"
    else:
        page_label = "References - excluded from body limit"
    canvas.drawRightString(7.95 * inch, 0.24 * inch, page_label)
    canvas.restoreState()


def paragraph_table(rows, widths, styles, row_backgrounds=True, font_size=6.8, leading=8.0):
    header_style, cell_style = styles
    wrapped = []
    for row_index, row in enumerate(rows):
        style = header_style if row_index == 0 else cell_style
        wrapped.append([Paragraph(str(value), style) for value in row])
    table = Table(wrapped, colWidths=widths, repeatRows=1)
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), leading),
    ]
    if row_backgrounds and len(rows) > 1:
        commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]))
    table.setStyle(TableStyle(commands))
    return table


def _diverging_color(value):
    value = max(-1.0, min(1.0, value))
    if value < 0:
        amount = value + 1.0
        return colors.linearlyInterpolatedColor(colors.HexColor("#3166B0"), colors.white, 0, 1, amount)
    return colors.linearlyInterpolatedColor(colors.white, colors.HexColor("#B5273E"), 0, 1, value)


def make_eda_drawing():
    drawing = Drawing(525, 205)
    drawing.add(String(262, 194, "Figure 1. EDA summary for the agreed 1,600-example dataset", textAnchor="middle", fontName="Helvetica-Bold", fontSize=9.5, fillColor=NAVY))

    # Panel A: standardized target mean shift.
    x0, y0, panel_w, panel_h = 8, 18, 165, 158
    drawing.add(String(x0, 178, "A. O4a - O3a target shift", fontName="Helvetica-Bold", fontSize=7.5, fillColor=INK))
    drawing.add(String(x0, 168, "standardized mean difference", fontName="Helvetica", fontSize=6.2, fillColor=MUTED))
    labels = ["chirp mass", "mass ratio", "chi_eff", "distance"]
    values = [-0.173, -0.158, -0.007, 0.118]
    center_x = x0 + 92
    scale = 280
    drawing.add(Line(center_x, y0 + 8, center_x, y0 + panel_h - 18, strokeColor=GRID, strokeWidth=0.8))
    for index, (label, value) in enumerate(zip(labels, values)):
        y = y0 + panel_h - 38 - index * 29
        drawing.add(String(x0, y + 2, label, fontSize=6.5, fillColor=INK))
        width = abs(value) * scale
        color = BLUE if value < 0 else ORANGE
        left = center_x - width if value < 0 else center_x
        drawing.add(Rect(left, y - 2, width, 9, fillColor=color, strokeColor=None))
        anchor = "end" if value < 0 else "start"
        text_x = left - 3 if value < 0 else left + width + 3
        drawing.add(String(text_x, y, f"{value:+.2f}", textAnchor=anchor, fontSize=6.2, fillColor=INK))

    # Panel B: target correlation heatmap.
    x1, y1 = 188, 18
    drawing.add(String(x1, 178, "B. Target correlation", fontName="Helvetica-Bold", fontSize=7.5, fillColor=INK))
    corr = [
        [1.00, 0.62, 0.01, 0.06],
        [0.62, 1.00, -0.02, 0.04],
        [0.01, -0.02, 1.00, 0.00],
        [0.06, 0.04, 0.00, 1.00],
    ]
    short = ["Mc", "q", "chi", "dL"]
    cell = 26
    hx, hy = x1 + 26, y1 + 31
    for row in range(4):
        drawing.add(String(hx - 5, hy + (3 - row) * cell + 8, short[row], textAnchor="end", fontSize=6.2, fillColor=INK))
        for column in range(4):
            value = corr[row][column]
            cx = hx + column * cell
            cy = hy + (3 - row) * cell
            drawing.add(Rect(cx, cy, cell, cell, fillColor=_diverging_color(value), strokeColor=colors.white, strokeWidth=0.5))
            drawing.add(String(cx + cell / 2, cy + 9, f"{value:.2f}", textAnchor="middle", fontSize=5.8, fillColor=colors.white if abs(value) > 0.55 else INK))
    for column, label in enumerate(short):
        drawing.add(String(hx + column * cell + cell / 2, hy - 10, label, textAnchor="middle", fontSize=6.2, fillColor=INK))

    # Panel C: ratios of processed-input feature medians.
    x2, y2 = 338, 18
    drawing.add(String(x2, 178, "C. O4a / O3a input median", fontName="Helvetica-Bold", fontSize=7.5, fillColor=INK))
    feature_labels = ["RMS", "peak/RMS", "centroid", "35-100 Hz", "100-200 Hz", "200-350 Hz"]
    ratios = [1.148, 1.019, 0.887, 1.422, 0.930, 0.771]
    chart_left = x2 + 61
    chart_width = 105
    xmin, xmax = 0.70, 1.45
    baseline_x = chart_left + (1.0 - xmin) / (xmax - xmin) * chart_width
    drawing.add(Line(baseline_x, y2 + 4, baseline_x, y2 + 142, strokeColor=GRID, strokeWidth=0.8))
    for index, (label, ratio) in enumerate(zip(feature_labels, ratios)):
        y = y2 + 136 - index * 22
        drawing.add(String(x2, y + 1, label, fontSize=6.2, fillColor=INK))
        endpoint = chart_left + (ratio - xmin) / (xmax - xmin) * chart_width
        left = min(endpoint, baseline_x)
        width = abs(endpoint - baseline_x)
        color = ORANGE if ratio >= 1 else BLUE
        drawing.add(Rect(left, y - 2, width, 8, fillColor=color, strokeColor=None))
        drawing.add(String(chart_left + chart_width + 4, y, f"{ratio:.2f}x", fontSize=6.0, fillColor=INK))
    drawing.add(String(x2 + 72, y2 - 1, "1.0 = no run shift", fontSize=5.8, fillColor=MUTED))
    return drawing


def make_results_drawing():
    drawing = Drawing(525, 176)
    drawing.add(String(262, 165, "Figure 2. Point-error and posterior-coverage comparison by observing run", textAnchor="middle", fontName="Helvetica-Bold", fontSize=9.2, fillColor=NAVY))

    # Panel A: average MAE relative to the mean baseline.
    x0, y0 = 15, 24
    drawing.add(String(x0, 148, "A. Mean normalized MAE", fontName="Helvetica-Bold", fontSize=7.4, fillColor=INK))
    drawing.add(String(x0, 138, "lower is better; baseline = 1", fontSize=6.1, fillColor=MUTED))
    models = ["Mean", "Ridge", "NPE median"]
    o3a = [1.000, 0.964, 1.024]
    o4a = [1.000, 0.986, 1.064]
    chart_x, chart_y, chart_w, chart_h = x0 + 34, y0, 190, 100
    ymin, ymax = 0.90, 1.10
    drawing.add(Line(chart_x, chart_y, chart_x + chart_w, chart_y, strokeColor=INK, strokeWidth=0.7))
    drawing.add(Line(chart_x, chart_y, chart_x, chart_y + chart_h, strokeColor=INK, strokeWidth=0.7))
    baseline_y = chart_y + (1.0 - ymin) / (ymax - ymin) * chart_h
    drawing.add(Line(chart_x, baseline_y, chart_x + chart_w, baseline_y, strokeColor=GRID, strokeWidth=0.8))
    for tick in [0.9, 1.0, 1.1]:
        ty = chart_y + (tick - ymin) / (ymax - ymin) * chart_h
        drawing.add(String(chart_x - 4, ty - 2, f"{tick:.1f}", textAnchor="end", fontSize=5.8, fillColor=MUTED))
    group_w = chart_w / 3
    for index, model in enumerate(models):
        gx = chart_x + index * group_w + 12
        for offset, value, color in [(0, o3a[index], BLUE), (15, o4a[index], ORANGE)]:
            height = (value - ymin) / (ymax - ymin) * chart_h
            drawing.add(Rect(gx + offset, chart_y, 12, height, fillColor=color, strokeColor=None))
        drawing.add(String(gx + 13, chart_y - 12, model, textAnchor="middle", fontSize=5.9, fillColor=INK))
    drawing.add(Rect(x0 + 2, y0 + 5, 8, 8, fillColor=BLUE, strokeColor=None))
    drawing.add(String(x0 + 13, y0 + 6, "O3a", fontSize=6, fillColor=INK))
    drawing.add(Rect(x0 + 2, y0 - 7, 8, 8, fillColor=ORANGE, strokeColor=None))
    drawing.add(String(x0 + 13, y0 - 6, "O4a", fontSize=6, fillColor=INK))

    # Panel B: 90% posterior coverage.
    x1 = 286
    drawing.add(String(x1, 148, "B. Observed coverage of nominal 90% intervals", fontName="Helvetica-Bold", fontSize=7.4, fillColor=INK))
    parameters = ["Mc", "q", "chi", "dL"]
    o3_cov = [1.000, 0.860, 0.980, 0.680]
    o4_cov = [0.995, 0.8525, 0.970, 0.715]
    chart_x, chart_y, chart_w, chart_h = x1 + 32, y0, 190, 100
    ymin, ymax = 0.60, 1.05
    drawing.add(Line(chart_x, chart_y, chart_x + chart_w, chart_y, strokeColor=INK, strokeWidth=0.7))
    drawing.add(Line(chart_x, chart_y, chart_x, chart_y + chart_h, strokeColor=INK, strokeWidth=0.7))
    ideal_y = chart_y + (0.9 - ymin) / (ymax - ymin) * chart_h
    drawing.add(Line(chart_x, ideal_y, chart_x + chart_w, ideal_y, strokeColor=GREEN, strokeWidth=1, strokeDashArray=[3, 2]))
    drawing.add(String(chart_x + chart_w - 2, ideal_y + 3, "ideal 0.90", textAnchor="end", fontSize=5.8, fillColor=GREEN))
    for tick in [0.6, 0.8, 1.0]:
        ty = chart_y + (tick - ymin) / (ymax - ymin) * chart_h
        drawing.add(String(chart_x - 4, ty - 2, f"{tick:.1f}", textAnchor="end", fontSize=5.8, fillColor=MUTED))
    group_w = chart_w / 4
    for index, label in enumerate(parameters):
        gx = chart_x + index * group_w + 9
        for offset, value, color in [(0, o3_cov[index], BLUE), (13, o4_cov[index], ORANGE)]:
            height = (value - ymin) / (ymax - ymin) * chart_h
            drawing.add(Rect(gx + offset, chart_y, 10, height, fillColor=color, strokeColor=None))
        drawing.add(String(gx + 11, chart_y - 12, label, textAnchor="middle", fontSize=6.1, fillColor=INK))
    return drawing


def build_report(output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = BaseDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.47 * inch,
        bottomMargin=0.52 * inch,
        title="Cross-Run Calibration of Gravitational-Wave Parameter Inference",
        author="Ali Lordifar, Kennedy Goliman, Noah Fonck, Aaron Rassiq",
        subject="DSC 207 Final Project Report",
    )
    frame = Frame(document.leftMargin, document.bottomMargin, document.width, document.height, id="main")
    document.addPageTemplates(PageTemplate(id="report", frames=[frame], onPage=footer))

    base = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.2, leading=19, textColor=NAVY, alignment=TA_CENTER, spaceAfter=3)
    subtitle = ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=8.3, leading=10, textColor=MUTED, alignment=TA_CENTER, spaceAfter=5)
    h1 = ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=11.3, leading=12.7, textColor=NAVY, spaceBefore=4, spaceAfter=2.5)
    h2 = ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=8.8, leading=10.2, textColor=BLUE, spaceBefore=3, spaceAfter=1.5)
    body = ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica", fontSize=7.85, leading=9.5, textColor=INK, alignment=TA_LEFT, spaceAfter=3)
    compact = ParagraphStyle("Compact", parent=body, fontSize=7.25, leading=8.55, spaceAfter=2.3)
    small = ParagraphStyle("Small", parent=body, fontSize=6.65, leading=7.75, spaceAfter=2)
    caption = ParagraphStyle("Caption", parent=small, fontName="Helvetica-Oblique", textColor=MUTED, leading=7.7, spaceBefore=1, spaceAfter=3)
    callout = ParagraphStyle("Callout", parent=compact, backColor=PALE_BLUE, borderColor=BLUE, borderWidth=0.6, borderPadding=5, leading=8.8, spaceBefore=2.5, spaceAfter=4)
    caution = ParagraphStyle("Caution", parent=compact, backColor=PALE_ORANGE, borderColor=ORANGE, borderWidth=0.6, borderPadding=5, leading=8.8, spaceBefore=2.5, spaceAfter=4)
    table_head = ParagraphStyle("TableHead", parent=small, fontName="Helvetica-Bold", fontSize=6.5, leading=7.2, textColor=colors.white)
    table_cell = ParagraphStyle("TableCell", parent=small, fontSize=6.35, leading=7.35, textColor=INK)

    story = []

    # PAGE 1: team, abstract, introduction, related work.
    story += [
        Paragraph("Cross-Run Calibration of Gravitational-Wave<br/>Neural Posterior Estimation", title),
        Paragraph("DSC 207 Final Project Report", subtitle),
    ]
    team_rows = [
        ["Team member", "Berkeley email", "Team member", "Berkeley email"],
        ["Ali Lordifar", "ali_lordifar@berkeley.edu", "Kennedy Goliman", "kennedyg@berkeley.edu"],
        ["Noah Fonck", "noahfonck@berkeley.edu", "Aaron Rassiq", "aaronrassiq@berkeley.edu"],
    ]
    story += [paragraph_table(team_rows, [1.05 * inch, 2.18 * inch, 1.05 * inch, 2.18 * inch], (table_head, table_cell), font_size=6.7, leading=7.6)]
    story += [Paragraph("Abstract", h1), Paragraph(
        "Fast neural posterior estimation could make gravitational-wave parameter inference practical at low latency, but a model trained on one detector era may become silently miscalibrated when the noise distribution changes. We study binary-black-hole signals simulated with IMRPhenomD and injected into real LIGO Hanford noise, training on O3a and testing both within O3a and across the O4a upgrade. We compare a mean baseline, standardized multi-output Ridge regression, and sequential neural posterior estimation with a masked autoregressive flow (MAF). Ridge modestly improves chirp-mass prediction, while the MAF produces full posteriors but does not consistently improve point estimates and is not uniformly calibrated: nominal 90% distance coverage is 68.0% on O3a and 71.5% on O4a. Matched-size rank diagnostics show no consistent degradation across every parameter on O4a, but limited O3a test size, shared noise segments, and differing accepted target populations prevent a claim of robustness.", body)]
    story += [Paragraph("1. Introduction", h1), Paragraph(
        "Gravitational-wave parameter estimation converts a noisy detector time series into physical properties of the source. Traditional Bayesian samplers are accurate but computationally expensive; amortized machine learning can return estimates or posterior samples rapidly after training. Reliability matters as much as speed: an apparently accurate model with under-covered credible intervals can distort population and cosmological conclusions. Our question is therefore not only whether predictions remain accurate, but whether posterior uncertainty learned from O3a noise remains trustworthy on O4a noise after a documented detector upgrade.", body),
        Paragraph("LIGO strain is a difficult machine-learning input because the astrophysical waveform is short, the background is colored and nonstationary, and detector sensitivity changes over time. Confirmed events are also too rare to provide a large supervised training set. We therefore simulate signals with known physical parameters, inject them into real detector noise, and ask the models to recover those labels. The O3a-to-O4a boundary creates a realistic domain-shift experiment: waveform physics is controlled, while the measured detector environment changes.", body),
        Paragraph("<b>Input/output definition.</b> The input to our algorithm is a 4-second, 16,384-sample H1 strain time series that has been whitened, bandpassed to 35-350 Hz, and centered on a simulated merger. We use a mean baseline, Ridge regression, and SNPE with a MAF to predict chirp mass, mass ratio, effective spin, and luminosity distance. O3a provides development and within-run test data; O4a is an evaluation-only distribution-shift subgroup.", callout)]
    story += [Paragraph("2. Related work", h1), Paragraph(
        "<b>Amortized flow-based inference.</b> Green, Simpson, and Gair [1] showed that autoregressive normalizing flows can map detector strain directly to fast posterior samples while retaining parameter degeneracies. Dax et al.'s DINGO-IS [2] represents a stronger current approach: a neural posterior supplies a rapid proposal, then importance weights correct network error and provide a failure diagnostic. These methods offer speed and expressive posteriors, but require large simulations and can fail when real inputs depart from the training distribution. Our smaller study uses the same broad flow idea but deliberately stresses a run-to-run noise shift and lacks an importance-sampling correction.", compact),
        Paragraph("<b>Noise shift and calibration.</b> Wildberger et al. [3] condition DINGO on detector PSDs and forecast future PSD distributions, enabling inference beyond the noise conditions already observed; this directly targets domain shift but adds a learned noise model. Talts et al. [4] introduced simulation-based calibration (SBC), where true simulated parameters should have uniform ranks within posterior draws. SBC can reveal bias or over/under-dispersion, although passing marginal rank checks is not proof of an informative joint posterior. We combine the practical cross-run question of [3] with rank and coverage diagnostics motivated by [4], comparing O3a and matched-size O4a subsets rather than claiming equivalence from unequal sample sizes.", compact),
        Paragraph("<b>Comparison to our scope.</b> Conventional MCMC and nested sampling remain important reference methods because they target the likelihood-defined posterior directly, but their per-event cost limits low-latency use. DINGO-IS is closer to the state of the art because importance reweighting corrects the neural proposal and exposes failures through sampling efficiency [2]. Our project is deliberately smaller: one detector, four parameters, 1,600 injections, and no likelihood correction. Its contribution is an auditable comparison of simple point baselines and a neural posterior under a real observing-run shift, with explicit evidence about where uncertainty succeeds or fails.", compact),
        PageBreak(),
    ]

    # PAGE 2: dataset and EDA.
    story += [Paragraph("3. Dataset, preprocessing, and exploratory analysis", h1), Paragraph(
        "<b>Source and scale.</b> We use public LIGO Hanford (H1) strain from the Gravitational Wave Open Science Center [5]. Sixteen event-free, quality-checked noise segments (eight per run) each contain 1,024 seconds at 4,096 Hz: 67,108,864 raw samples total, approximately 1.07 GB as float64. PyCBC IMRPhenomD binary-black-hole waveforms were drawn from the project priors and retained after an optimal-SNR threshold of 8. O3a accepted 800 of 1,375 attempts and O4a accepted 800 of 847. After preprocessing, the archived input matrix contains 1,600 by 16,384 float64 values plus four targets and occupies 209.77 MB before ZIP compression.", body)]
    split_rows = [
        ["Run / split", "Examples", "Role", "Model-selection access"],
        ["O3a fit", "600", "Fit mean, Ridge, and MAF", "Yes"],
        ["O3a validation", "150", "Ridge alpha selection; external flow check", "Yes"],
        ["O3a held-out test", "50", "Within-run final evaluation", "No"],
        ["O4a held-out test", "800", "Cross-run final evaluation", "No"],
    ]
    story += [paragraph_table(split_rows, [1.35 * inch, 0.72 * inch, 2.55 * inch, 2.55 * inch], (table_head, table_cell))]
    process_rows = [
        ["Data requirement", "Implemented treatment"],
        ["Missing/invalid values", "No imputation. Empty, wrong-length, nonfinite, gap-containing, or failed-quality segments are rejected; all archived arrays are finite."],
        ["Outliers", "Event windows and implausible strain are excluded before injection. Seven near-merger sample columns exceeded 10x IQR in one strong fitting injection; the finite row was retained and documented."],
        ["Scaling/normalization", "Run-specific Welch PSD whitening; zero-phase fourth-order Butterworth 35-350 Hz bandpass; 4-second crop. Ridge standardizes each time column; sbi independently z-scores inputs and targets."],
        ["Categoricals/feature selection", "No categorical model input. Run is an evaluation subgroup, not a feature. Physics-guided selection retains the merger-centered window and analysis band; Ridge and MAF consume all 16,384 samples."],
    ]
    story += [Spacer(1, 3), paragraph_table(process_rows, [1.42 * inch, 5.75 * inch], (table_head, table_cell), font_size=6.35, leading=7.25), Spacer(1, 3), make_eda_drawing(), Paragraph(
        "Figure 1 summarizes the executed EDA. Target histograms show broad overlap but lower O4a mean chirp mass (41.99 versus 45.09 solar masses), lower mean mass ratio (0.542 versus 0.582), and higher median distance (1,566 versus 1,503 Mpc); pairwise plots show these are independent finite draws rather than label-matched runs. The correlation heatmap and pair plots identify chirp mass-mass ratio as the only substantial linear relationship (r = 0.62; all other absolute r values are at most 0.06), reflecting the binary-mass parameterization rather than learned importance. Representative strain and processed-ASD plots show finite merger-centered transients and the expected band-limited spectrum. Feature boxplots show an input shift: O4a median RMS is 20.44 versus 17.80, spectral centroid is 155.6 versus 175.4 Hz, 35-100 Hz power is 1.42x O3a, and 200-350 Hz power is 0.77x O3a. These shifts motivate subgroup evaluation, but cannot be attributed only to detector noise because labels are unmatched.", caption),
        Paragraph("<b>Data-quality caveats.</b> SHA-256, shape, finiteness, and exact-row duplicate checks pass; no waveform is duplicated across splits. However, row-level noise IDs are absent from the agreed archive, and Kennedy's source audit shows the random O3a row split reuses the same eight noise recordings across fit/validation/test. The metadata field <font name='Courier'>crop_window_sec=2.0</font> also differs from the observed 4.0-second array duration, likely reflecting a half-window convention that should be clarified.", caution),
        PageBreak(),
    ]

    # PAGE 3: methods.
    story += [Paragraph("4. Methods", h1), Paragraph(
        "All three algorithms are multi-output regressors over the same four physical targets. The baseline and Ridge quantify point-prediction skill; the MAF addresses the primary scientific goal by estimating a conditional posterior rather than only a point. Models are frozen before either final test set is opened.", body)]
    story += [Paragraph("4.1 Mean baseline", h2), Paragraph(
        "The baseline uses scikit-learn's <font name='Courier'>DummyRegressor(strategy='mean')</font>. For every signal it returns the four target means estimated from the 600 O3a fitting examples. It ignores strain and therefore measures whether a model extracts information beyond the accepted simulation population. This deterministic implementation is appropriate because the calculation is a simple sample mean with no trainable representation or optimization benefit from a neural framework.", body)]
    story += [Paragraph("4.2 Standardized Ridge regression", h2), Paragraph(
        "Ridge is a linear multi-output model, y_hat = XW + b, fit by minimizing squared error plus alpha times the squared coefficient norm. Every one of the 16,384 time columns is standardized using O3a fitting statistics, then one shared regularization value controls variance across the high-dimensional coefficient matrix. The L2 penalty is appropriate when p greatly exceeds n and neighboring strain samples are correlated. The implementation uses scikit-learn because Ridge is a convex, mature linear-algebra benchmark with deterministic fitting; this keeps the point baseline transparent and computationally inexpensive.", body)]
    story += [Paragraph("4.3 Neural posterior estimation with a MAF", h2), Paragraph(
        "The nonlinear model uses <font name='Courier'>sbi</font>'s NPE_C (SNPE) with a masked autoregressive flow. Conditioned on strain x, a sequence of invertible autoregressive transforms maps a simple base density into q(theta | x), preserving a tractable density and enabling rapid posterior draws. Five transforms with 50 hidden features model dependencies among chirp mass, mass ratio, spin, and distance. Independent z-scoring of x and theta stabilizes training. The implementation uses PyTorch through sbi because sbi's tested simulation-based-inference trainers, posterior wrappers, support handling, and sampling diagnostics are PyTorch-native; using that stack avoids reproducing specialized posterior machinery from scratch.", body)]
    config_rows = [
        ["Algorithm", "Training configuration", "Output"],
        ["Mean baseline", "600 O3a fit rows; no hyperparameters", "Four target means"],
        ["Ridge", "StandardScaler; 15 alpha values from 1e-2 to 1e12; selected alpha = 1e5 by mean validation R^2", "Four point predictions"],
        ["NPE + MAF", "PyTorch/sbi; 5 transforms; 50 hidden features; batch 64; learning rate 5e-4; 10% internal stopping split; patience 20; max 200", "Joint posterior and median"],
    ]
    story += [paragraph_table(config_rows, [1.15 * inch, 4.38 * inch, 1.64 * inch], (table_head, table_cell), font_size=6.45, leading=7.55), Paragraph(
        "<b>Framework scope.</b> scikit-learn is used only for the mean and Ridge point-estimation benchmarks. PyTorch is used only through sbi for neural density estimation, posterior sampling, interval construction, and rank diagnostics. The frameworks do not change the held-out splits or evaluation metrics.", callout)]
    tradeoff_rows = [
        ["Property", "Mean baseline", "Ridge", "NPE + MAF"],
        ["Uses strain", "No", "Yes, linear", "Yes, nonlinear conditional density"],
        ["Regularization", "Not applicable", "L2 coefficient penalty", "Early stopping and internal z-scoring"],
        ["Uncertainty output", "None", "None", "Joint posterior samples and density"],
        ["Primary diagnostic", "MAE/RMSE/R^2", "Validation-selected point metrics", "Coverage, interval width, ranks, and point metrics"],
        ["Main risk", "Underfitting", "High-dimensional linear bias", "Broad/miscalibrated posterior with limited simulations"],
    ]
    story += [Paragraph("4.4 Algorithmic tradeoffs", h2), paragraph_table(tradeoff_rows, [1.23 * inch, 1.55 * inch, 1.78 * inch, 2.61 * inch], (table_head, table_cell), font_size=6.2, leading=7.15)]
    story += [Paragraph("4.5 Posterior summaries and calibration", h2), Paragraph(
        "For every held-out strain, the trained flow attempts two bounded sampling calls and retains 512 finite draws. The componentwise median gives a point estimate; central 50%, 80%, 90%, and 95% intervals measure uncertainty. Coverage compares the truth with those intervals. Rank values record the fraction of posterior samples below the known simulated truth and should be approximately uniform under marginal calibration. We report KS distance from a uniform distribution and compare O3a against 100 O4a subsamples of equal size. These checks are complementary: point error measures usefulness, coverage detects interval failure, and rank shape exposes bias or dispersion.", compact),
        Paragraph("4.6 Why the three-model progression is useful", h2), Paragraph(
        "The mean exposes prior-population difficulty; Ridge asks whether a regularized linear map can recover signal from raw strain; the MAF tests whether nonlinear conditional density estimation adds informative uncertainty. This progression prevents a complex posterior model from being judged only in isolation. It also reveals a key scientific distinction: a model may produce broad intervals with high coverage while still providing weak point estimates, or achieve modest point accuracy while providing no posterior at all.", body),
        Paragraph("<b>Implementation ownership.</b> Ali established the end-to-end acquisition, simulation, and calibration design; Kennedy validated preprocessing; Noah implemented the final EDA and input-shift audit; Aaron implemented the three model evaluations and posterior experiments. The corresponding one-owner notebooks are listed on page 5.", compact),
        PageBreak(),
    ]

    # PAGE 4: experiments and results.
    story += [Paragraph("5. Experiments, results, and discussion", h1), Paragraph(
        "<b>Protocol and tuning.</b> The 750-row O3a development array is deterministically divided into 600 fit and 150 validation rows with seed 7. Ridge searches 15 logarithmically spaced alpha values and selects 1e5 using mean validation R^2, giving every target equal weight. The MAF reserves 60 of the 600 fitting rows for internal early stopping and converges after 27 epochs; the remaining external 150 rows provide a log-density check. No model is refit or retuned after test results are viewed. Point performance uses MAE, RMSE, and R^2 per target. For the MAF, 512 posterior samples per example support central interval coverage, interval width, and marginal rank KS statistics.", body),
        Paragraph("<b>Subgroups.</b> O3a held-out examples measure within-run performance; O4a examples measure cross-run performance. Because O4a has 800 examples versus 50 O3a, rank comparisons use 100 seeded O4a subsamples of size 50. All 50 O3a and 800 O4a posterior-sampling attempts succeeded.", compact)]
    mae_rows = [
        ["Run", "Model", "Chirp mass MAE", "Mass-ratio MAE", "chi_eff MAE", "Distance MAE (Mpc)"],
        ["O3a", "Mean", "15.36", "0.2387", "0.1497", "335.52"],
        ["O3a", "Ridge", "14.02", "0.2280", "0.1504", "329.63"],
        ["O3a", "NPE median", "15.68", "0.2233", "0.1504", "380.17"],
        ["O4a", "Mean", "15.90", "0.2273", "0.1507", "321.68"],
        ["O4a", "Ridge", "15.24", "0.2234", "0.1504", "322.48"],
        ["O4a", "NPE median", "15.68", "0.2214", "0.1645", "387.78"],
    ]
    story += [Paragraph("Table 1. Held-out point-prediction performance (lower MAE is better).", h2), paragraph_table(mae_rows, [0.52 * inch, 0.95 * inch, 1.32 * inch, 1.30 * inch, 1.10 * inch, 1.60 * inch], (table_head, table_cell), font_size=6.1, leading=7.0)]
    uncertainty_rows = [
        ["Parameter", "O3a 90% coverage", "O4a 90% coverage", "O3a KS", "O4a matched KS median"],
        ["Chirp mass", "100.0%", "99.5%", "0.1617", "0.1570"],
        ["Mass ratio", "86.0%", "85.25%", "0.1423", "0.1344"],
        ["chi_eff", "98.0%", "97.0%", "0.1231", "0.1820"],
        ["Distance", "68.0%", "71.5%", "0.2588", "0.2736"],
    ]
    story += [Spacer(1, 3), Paragraph("Table 2. Posterior interval and rank diagnostics (KS closer to zero is better).", h2), paragraph_table(uncertainty_rows, [1.32 * inch, 1.38 * inch, 1.38 * inch, 1.12 * inch, 1.65 * inch], (table_head, table_cell), font_size=6.2, leading=7.15), Spacer(1, 2), make_results_drawing()]
    story += [Paragraph(
        "<b>Model comparison.</b> Ridge is the strongest point estimator overall, especially for chirp mass: O3a MAE falls 8.8% below the mean baseline and R^2 reaches 0.170; on O4a the gain is 4.1% and R^2 is 0.044. Mass-ratio gains are smaller, and neither spin nor distance is recovered reliably. The NPE median does not consistently beat the simpler models; its O4a distance MAE is 387.78 Mpc versus 321.68 for the mean. However, the NPE uniquely returns uncertainty. Chirp-mass and spin intervals over-cover and are broad, while distance under-covers in both runs. Matched-size KS results do not show a uniform O4a worsening: chirp mass and mass ratio are slightly closer to uniform, while spin and distance are worse.", body),
        Paragraph("<b>Overfitting and threats to validity.</b> Ridge regularization, fit-only scaling, a separate validation set, MAF early stopping, and frozen test evaluation reduce ordinary overfitting. The larger threat is dependence: 600 fitting rows share only eight O3a noise recordings, and every O3a source segment contributes to multiple splits. Thus row count overstates independent environmental diversity. The 16,384-dimensional input, small development set, unmatched accepted target populations, SNR selection, broad MAF support (including negative spin not seen in training), and one documented near-merger outlier further limit causal attribution. Results support a cautious comparison, not proof that the detector upgrade has no effect.", caution),
        PageBreak(),
    ]

    # PAGE 5: conclusions and contributions.
    story += [Paragraph("6. Conclusions", h1), Paragraph(
        "We built an end-to-end experiment that injects labeled binary-black-hole signals into real LIGO noise, converts them to model-ready strain, and compares point and posterior estimators within O3a and across O4a. Ridge is the best-performing point algorithm overall, but its gains are modest and concentrated in chirp mass. The MAF is the only algorithm that models the joint posterior, yet its median is often worse than Ridge and its uncertainty is not uniformly calibrated: distance intervals under-cover while chirp-mass intervals are extremely broad. Consequently, model complexity did not substitute for data scale, independent noise diversity, or careful calibration.", body),
        Paragraph(
        "The cross-run result is nuanced. O4a inputs show a clear frequency and amplitude shift, but matched-size rank diagnostics do not worsen consistently across all four targets; calibration is already weak in O3a. With more time and compute, we would create group-disjoint splits over many more noise segments, condition directly on PSD, expand simulations and detector channels, constrain posterior support to the simulated prior, repeat training across seeds, and add DINGO-style importance reweighting. We would also reproduce the linear and neural experiments in TensorFlow as a direct framework comparison while preserving the same frozen splits and metrics.", body)]
    selection_rows = [
        ["Decision", "Selected algorithm", "Rationale"],
        ["Current point prediction", "Ridge", "Lowest overall normalized MAE; clearest gain is chirp mass, with deterministic and inexpensive fitting."],
        ["Uncertainty research", "NPE + MAF", "Only model that returns a joint posterior, but current intervals require calibration improvement before deployment."],
        ["Sanity benchmark", "Mean baseline", "Essential reference showing that some targets are not learned reliably beyond accepted-population averages."],
    ]
    story += [Paragraph("6.1 Final model selection", h2), paragraph_table(selection_rows, [1.50 * inch, 1.37 * inch, 4.30 * inch], (table_head, table_cell), font_size=6.3, leading=7.25)]
    priority_rows = [
        ["Priority", "Proposed experiment", "Expected benefit"],
        ["Independent domains", "Group splits by noise segment and add many segments per run", "Measure generalization without shared-background leakage"],
        ["Noise awareness", "Condition the posterior on PSD or a learned noise embedding", "Separate source inference from detector-state variation"],
        ["Posterior reliability", "Constrain support and add DINGO-style importance reweighting", "Correct proposal errors and flag low-efficiency failures"],
        ["Robustness", "Repeat seeds and expand simulations, detectors, glitches, and waveform families", "Quantify variance and broaden deployment conditions"],
    ]
    story += [Paragraph("6.2 Future-work priorities", h2), paragraph_table(priority_rows, [1.28 * inch, 3.58 * inch, 2.31 * inch], (table_head, table_cell), font_size=6.2, leading=7.15)]
    story += [Paragraph("7. Contributions and notebook ownership", h1)]
    contribution_rows = [
        ["Member", "Owned notebook", "Methods and experiment contribution"],
        ["Ali Lordifar", "notebooks/main.ipynb", "Designed and integrated the end-to-end GWOSC acquisition, injection, preprocessing, SNPE/SBC pipeline, checkpointing, PSD-drift experiment, and original cross-run calibration interpretation; maintained repository documentation and tests."],
        ["Kennedy Goliman", "notebooks/data_preprocessing_kennedy.ipynb", "Implemented and validated the whitening, bandpass, crop, PSD, dataset reconstruction, SNR-selection, and leakage-audit methods; reproduced stored training examples and quantified run-specific preprocessing behavior."],
        ["Noah Fonck", "notebooks/02_exploratory_data_analysis.ipynb", "Implemented the final checksum/split audit and EDA experiments on Aaron's agreed dataset: parameter distributions, target relationships, representative strain/ASD, duplicate checks, and chunked O3a/O4a input-shift summaries."],
        ["Aaron Rassiq", "notebooks/03_modelling.ipynb", "Implemented the mean, tuned Ridge, and sbi/PyTorch MAF methods; ran validation, outlier diagnostics, O3a/O4a point metrics, posterior sampling, coverage, matched-size KS experiments, exports, and final model limitations."],
    ]
    story += [paragraph_table(contribution_rows, [1.00 * inch, 2.05 * inch, 4.12 * inch], (table_head, table_cell), font_size=6.25, leading=7.25), Paragraph(
        "Notebook ownership is one person per listed notebook. Before submission, each owner should rerun their notebook from the top so visible code-cell numbering starts at 1 and saved outputs match the final report. Repository: <link href='https://github.com/alilordifar/ligo-parameter-inference' color='#2463A9'>github.com/alilordifar/ligo-parameter-inference</link>", callout),
        Paragraph("8. Reproducibility and reporting integrity", h1), Paragraph(
        "The final dataset SHA-256 is <font name='Courier'>a1ce81f1f52286844dc59c03070513297502d16ad30a8662fc8b06905997e727</font>. The report distinguishes executed results from limitations: it does not infer missing per-row noise provenance, does not mix PSD artifacts from an earlier dataset into Aaron's archive, and does not treat overlapping matched-size KS ranges as proof of equivalent calibration. The generator records all numerical values used in its figures and tables so the document can be updated when new experiments are run.", compact),
        Spacer(1, 4),
        Paragraph("Final takeaway", h2),
        Paragraph("The experiment demonstrates a real O3a-to-O4a model-input shift and limited inference quality under both runs. Ridge is the most defensible current point predictor; the MAF is valuable for posterior diagnostics but requires more data, better support, independent noise groups, and stronger calibration before scientific deployment.", callout),
        PageBreak(),
    ]

    # PAGE 6: references, excluded from body limit.
    story += [Paragraph("References", h1), Paragraph("This page is excluded from the five-page report-body limit.", subtitle)]
    references = [
        "[1] S. R. Green, C. Simpson, and J. Gair. \"Gravitational-wave parameter estimation with autoregressive neural network flows.\" <i>Physical Review D</i> 102, 104057 (2020). arXiv:2002.07656.",
        "[2] M. Dax, S. R. Green, J. Gair, M. Purrer, J. Wildberger, J. H. Macke, A. Buonanno, and B. Scholkopf. \"Neural Importance Sampling for Rapid and Reliable Gravitational-Wave Inference.\" <i>Physical Review Letters</i> 130, 171403 (2023). arXiv:2210.05686.",
        "[3] J. Wildberger, M. Dax, S. R. Green, J. Gair, M. Purrer, J. H. Macke, A. Buonanno, and B. Scholkopf. \"Adapting to Noise Distribution Shifts in Flow-Based Gravitational-Wave Inference.\" arXiv:2211.08801 (2022).",
        "[4] S. Talts, M. Betancourt, D. Simpson, A. Vehtari, and A. Gelman. \"Validating Bayesian Inference Algorithms with Simulation-Based Calibration.\" arXiv:1804.06788 (2018).",
        "[5] R. Abbott et al. \"Open Data from the First and Second Observing Runs of Advanced LIGO and Advanced Virgo.\" <i>SoftwareX</i> 13, 100658 (2021). Data accessed through the Gravitational Wave Open Science Center, https://gwosc.org/.",
    ]
    for reference in references:
        story.append(Paragraph(reference, body))
        story.append(Spacer(1, 4))
    story += [Paragraph("Repository sources", h1), Paragraph(
        "Project README and proposal; executed outputs in <font name='Courier'>notebooks/data_preprocessing_kennedy.ipynb</font> and <font name='Courier'>notebooks/03_modelling.ipynb</font>; executed verification copy of <font name='Courier'>notebooks/02_exploratory_data_analysis.ipynb</font>; Git history through 2026-12-03. All model metrics and EDA values reproduced in this report come from those project artifacts.", body)]

    document.build(story)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    result = build_report(arguments.output.resolve())
    print(result)
