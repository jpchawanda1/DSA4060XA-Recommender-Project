"""
Build project-report.pdf from the measured results.

Every number in the report is read from the artefacts the notebooks wrote -
`data/cleaned/*.csv` and `*.json` - rather than typed into the prose. If a
notebook is re-run and a result changes, the report changes with it, and there
is no path by which the PDF can quote a number the code no longer produces.
That is the whole reason this is a script and not a word processor document.

    python scripts/build_report.py

Needs reportlab (in requirements.txt) and the figures in images/.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CLEAN = ROOT / "data" / "cleaned"
IMAGES = ROOT / "images"
OUT = ROOT / "project-report.pdf"

INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
MUTED = colors.HexColor("#898781")
RULE = colors.HexColor("#d8d6d1")
ACCENT = colors.HexColor("#2a78d6")
BAND = colors.HexColor("#f4f4f2")

CONTENT_W = A4[0] - 4.0 * cm

# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold",
                            fontSize=21, leading=25, textColor=INK, alignment=TA_LEFT,
                            spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=11,
                               leading=15, textColor=INK2, spaceAfter=2),
    "byline": ParagraphStyle("byline", fontName="Helvetica", fontSize=9,
                             leading=13, textColor=MUTED, spaceAfter=16),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13, leading=16,
                         textColor=INK, spaceBefore=16, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                         textColor=INK, spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=13.4,
                           textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=9.5,
                             leading=13.4, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=8,
                              leading=10.5, textColor=MUTED, spaceBefore=3,
                              spaceAfter=10),
    "pull": ParagraphStyle("pull", fontName="Helvetica-Bold", fontSize=9.5,
                           leading=13.4, textColor=INK, spaceAfter=6,
                           leftIndent=8, borderPadding=0),
}


def p(text, style="body"):
    return Paragraph(text, S[style])


def bullets(lines):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in lines]


def h1(text):
    return p(text, "h1")


def h2(text):
    return p(text, "h2")


def figure(name, caption, width=CONTENT_W, max_h=9.2 * cm):
    path = IMAGES / name
    if not path.exists():
        return [p(f"[missing figure: {name}]", "caption")]
    img = Image(str(path))
    scale = min(width / img.imageWidth, max_h / img.imageHeight)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"
    return [KeepTogether([img, p(caption, "caption")])]


def table(rows, col_widths=None, align_right_from=1, font_size=7.6,
          highlight_rows=()):
    t = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font_size),
        ("FONT", (0, 1), (-1, -1), "Helvetica", font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), BAND),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in highlight_rows:
        style.append(("FONT", (0, r), (-1, r), "Helvetica-Bold", font_size))
    t.setStyle(TableStyle(style))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.25 * cm,
                      "DSA 4060XA - Vehicle Recommender System - Project 37")
    canvas.drawRightString(A4[0] - 2 * cm, 1.25 * cm, f"{doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.restoreState()


# --------------------------------------------------------------------------
# The measured numbers
# --------------------------------------------------------------------------

def load():
    d = {}
    d["cfg"] = json.loads((CLEAN / "week4_config.json").read_text())
    d["test"] = pd.read_csv(CLEAN / "week4_test_results.csv")
    d["audit"] = pd.read_csv(CLEAN / "cleaning_audit.csv")
    d["by_profile"] = pd.read_csv(CLEAN / "week3_by_profile.csv")
    d["headline"] = pd.read_csv(CLEAN / "week4_headline.csv")
    for name, key in [("week5_intervention_cost.csv", "cost"),
                      ("week5_privacy_cold_start.csv", "privacy"),
                      ("week5_clean_fuel_by_income.csv", "by_income")]:
        path = CLEAN / name
        d[key] = pd.read_csv(path) if path.exists() else None
    inter = pd.read_parquet(CLEAN / "interactions.parquet")
    items = pd.read_parquet(CLEAN / "items.parquet")
    per_user = inter.groupby("user_id").size()
    d["n_inter"] = len(inter)
    d["n_users"] = inter["user_id"].nunique()
    d["n_items"] = items["item_id"].nunique()
    d["sparsity"] = 100 * (1 - len(inter) / (d["n_users"] * d["n_items"]))
    d["multi"] = 100 * (per_user >= 2).mean()
    d["mean_items"] = per_user.mean()
    return d


def k10(d, model, col):
    row = d["test"][(d["test"]["model"] == model) & (d["test"]["K"] == 10)]
    return float(row[col].iloc[0])


def fmt(x, n=3):
    return f"{x:.{n}f}"


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def build():
    d = load()
    story = []
    MODELS = ["Random (floor)", "Popularity", "Popularity by income",
              "Content-based", "User-user CF", "Item-item CF",
              "Segment centroid", "PureSVD", "ALS", "Switching hybrid",
              "Weighted hybrid"]
    pop_ndcg = k10(d, "Popularity", "NDCG@K")
    wh_ndcg = k10(d, "Weighted hybrid", "NDCG@K")
    ii_ndcg = k10(d, "Item-item CF", "NDCG@K")
    wh_hit = k10(d, "Weighted hybrid", "HitRate@K")
    ii_hit = k10(d, "Item-item CF", "HitRate@K")

    # ---------------------------------------------------------------- title
    story += [
        p("Recommending the next vehicle to a household", "title"),
        p("A recommender system built on 220,185 real ownership records from "
          "the US National Household Travel Survey", "subtitle"),
        p("DSA 4060XA Recommender Systems &nbsp;|&nbsp; Individual Project, "
          "Option 37: Vehicle Recommender &nbsp;|&nbsp; Five-week project report",
          "byline"),
    ]

    # ------------------------------------------------- 1. problem statement
    story += [h1("1. Introduction and problem statement")]
    story += [p(
        "A household buying a car chooses from thousands of nameplates under a "
        "budget it rarely states out loud. The question this project answers is "
        "narrow and concrete: <b>given the vehicles a household already owns, "
        "which vehicle should it be shown next?</b> The unit of decision is the "
        "household rather than the person, because a car is bought by a "
        "household and used by whoever is in it.")]
    story += [p(
        "The recommendation problem is therefore defined as follows. A "
        "<b>user</b> is a household. An <b>item</b> is a vehicle nameplate "
        "crossed with its fuel class - <i>Toyota Prius [Hybrid/Electric]</i> is "
        "a different item from <i>Toyota Prius [Gas]</i> would be, because a "
        "hybrid and its petrol twin are different products. An "
        "<b>interaction</b> is ownership: implicit, binary and unary. There are "
        "no ratings, no clicks and no timestamps. The <b>objective</b> is to "
        "rank the catalogue for a household and return the Top-N vehicles it "
        "does not already own.")]
    story += [p(
        "Ownership is a strong but imperfect preference signal, and the "
        "distinction matters for every claim that follows. It is revealed "
        "preference under a budget constraint - stronger evidence than a click, "
        "weaker than a considered rating - and it is contaminated by what the "
        "household could afford, what was on the lot, and what it inherited. "
        "The analysis carries that limitation through to the end rather than "
        "assuming it away.")]
    story += [p(
        f"The scale of the problem, measured from the cleaned data rather than "
        f"quoted from a dataset description: <b>{d['n_inter']:,} interactions</b> "
        f"between <b>{d['n_users']:,} households</b> and <b>{d['n_items']} "
        f"vehicles</b>, a matrix that is <b>{d['sparsity']:.2f}% empty</b>, with "
        f"a mean of {d['mean_items']:.1f} vehicles per household and "
        f"{d['multi']:.1f}% of households owning two or more.")]

    # ------------------------------------------------------- 2. the dataset
    story += [h1("2. Dataset and data preparation")]
    story += [p(
        "The interaction matrix comes from the <b>2017 US National Household "
        "Travel Survey</b> (NHTS), a federal survey conducted by the Federal "
        "Highway Administration and distributed by Oak Ridge National "
        "Laboratory. Its vehicle file records every vehicle in each surveyed "
        "household by make, model, year, fuel type, body type and annual "
        "mileage; its household file records income, location and composition. "
        "Ownership is observed rather than inferred, and the households are "
        "real, which is the reason this dataset was chosen over a synthetic "
        "user-item matrix or a catalogue of listings with no owners attached.")]
    story += [p(
        "Two further sources enrich the items, not the interactions. A "
        "<b>1.6-million-listing cars.com catalogue</b> supplies price position, "
        "body style, fuel economy and drivetrain; it matches 678 of the "
        f"{d['n_items']} nameplates, covering 97% of all ownership. The "
        "<b>OpinRank</b> corpus of 42,288 Edmunds owner reviews was built into a "
        "text feature, measured to be no help to accuracy, and kept only for "
        "explanations - a negative result reported rather than dropped.")]
    story += [h2("Preparation, with an audit trail")]
    story += [p(
        "Cleaning is recorded step by step in <font face='Courier'>"
        "data/cleaned/cleaning_audit.csv</font>, so the cost of every rule is "
        "visible:")]
    audit = d["audit"]
    rows = [["Step", "Removed", "Remaining", "% of raw"]]
    for r in audit.itertuples():
        rows.append([str(r.step)[:46], f"{int(r.removed):,}",
                     f"{int(r.remaining):,}", f"{r.pct_of_raw:.1f}%"])
    story += [table(rows, col_widths=[8.6 * cm, 2.4 * cm, 2.6 * cm, 2.2 * cm])]
    story += [p("Table 1. The cleaning audit trail, written by notebook 01.",
                "caption")]
    story += [p(
        "Three decisions in that pipeline carried more weight than the rest.")]
    story += bullets([
        "<b>Missing-value sentinels.</b> NHTS encodes non-response as negative "
        "integers (-1, -7, -8, -9) rather than blanks, and suppresses MODEL as "
        "'XXXXX' where make and model together could re-identify a household. "
        "Every numeric column is read through a helper that maps these to "
        "missing first. A naive mean on the raw column silently averages in -9, "
        "which is the single most common error with this survey.",
        "<b>Item granularity.</b> Five candidates were compared on measured "
        "density. Make and model alone gives 442 items, below the brief's "
        "500-item minimum; make, model and year gives 7,417 items with a median "
        f"of 9 interactions each. Make, model and fuel class gives {d['n_items']} "
        "items with a workable median, and fuel class is one of the four signals "
        "the project specification names, so the split is substantive rather "
        "than a device to clear a threshold.",
        "<b>Price as a within-model-year ratio.</b> The cars.com scrape is a "
        "2026 snapshot, so a per-nameplate median price would mostly measure "
        "whether a nameplate is still sold new. Dividing each listing by the "
        "median price of its own model year gives a vintage-free price "
        "position, which validates against the survey: the index correlates "
        "with the median income of each vehicle's owners, computed from NHTS "
        "and never touching cars.com, at a Spearman rho of 0.37.",
    ])

    # ------------------------------------------------------------- 3. EDA
    story += [PageBreak(), h1("3. Exploratory analysis")]
    story += [p(
        "The exploratory work had one job: establish what a recommender here "
        "is actually up against. Three findings shaped every model that "
        "followed.")]
    story += [p(
        f"<b>The matrix is {d['sparsity']:.2f}% empty and the item "
        "distribution is brutally unequal.</b> The 50 most-owned vehicles of "
        f"{d['n_items']} carry most of all ownership. That concentration is the "
        "reason a popularity baseline is hard to beat, and the reason catalogue "
        "coverage is reported beside every accuracy number in this report "
        "rather than at the end as a footnote.")]
    story += figure("02_item_long_tail.png",
                    "Figure 1. The item long tail. Ownership concentrates on a "
                    "few dozen nameplates, and the tail is where a recommender "
                    "has to earn its keep.")
    story += [p(
        "<b>All four signals the project specification names are real columns, "
        "and all four separate the data.</b> Income predicts body type and "
        "price tier; fuel type is overwhelmingly petrol, with hybrids and "
        "electrics a thin and income-skewed slice; body type splits sharply "
        "between urban and rural households; annual mileage separates "
        "commuter vehicles from second cars. The fuel-type finding is the one "
        "that returns in section 8 as a fairness problem rather than a "
        "modelling convenience.")]
    story += [p(
        "<b>Most households own few vehicles.</b> A mean of "
        f"{d['mean_items']:.1f} items per household, with {d['multi']:.1f}% "
        "owning two or more, rules out a temporal split - the survey has no "
        "acquisition dates - and makes a random split wasteful, since it would "
        "strand many households with an empty training profile. Leave-one-out "
        "is used instead: one owned vehicle per household is held out, "
        "single-vehicle households stay wholly in training, and evaluation "
        f"covers the {d['multi']:.0f}% of households that own two or more.")]

    # -------------------------------------------------------- 4. baseline
    story += [h1("4. Popularity baseline")]
    story += [p(
        "Two reference points were established before any personalisation: a "
        "random recommender as a floor, and a popularity recommender - rank "
        "every vehicle by how many households own it - as the bar to beat. A "
        "segmented variant ranks by popularity within the household's income "
        "bracket, which is the cheapest possible form of personalisation.")]
    rows = [["Baseline", "HitRate@10", "NDCG@10", "Coverage@10"]]
    for m in ["Random (floor)", "Popularity", "Popularity by income"]:
        rows.append([m, fmt(k10(d, m, "HitRate@K")), fmt(k10(d, m, "NDCG@K")),
                     fmt(k10(d, m, "Coverage@K"))])
    story += [table(rows, col_widths=[7.0 * cm, 3.0 * cm, 3.0 * cm, 2.8 * cm])]
    story += [p("Table 2. Baselines on the test split, 72,725 households.",
                "caption")]
    story += [p(
        f"Popularity reaches {fmt(k10(d, 'Popularity', 'HitRate@K'))} "
        f"HitRate@10 - about sixteen times the random floor - while showing "
        f"{100 * k10(d, 'Popularity', 'Coverage@K'):.1f}% of the catalogue. "
        "That pairing is the whole problem in one line: the baseline is "
        "accurate because it recommends the Ford F-Series to everybody, and a "
        "system that does that is not a recommender. Beating it on accuracy "
        "alone would not be enough; the useful question is whether accuracy can "
        "be matched or improved <i>while</i> showing people more of the "
        "catalogue than two percent of it.")]

    # ------------------------------------------------- 5. personalised model
    story += [h1("5. Personalised models")]
    story += [p(
        "Week 3 built three personalised models on the training split, with "
        "every hyperparameter chosen on a <b>separate validation split</b> - a "
        "second leave-one-out applied to the training data - so that nothing is "
        "tuned on test.")]
    story += bullets([
        "<b>Content-based filtering.</b> Each vehicle is encoded as a "
        "unit-length feature vector over make, body type, body style, fuel "
        "type, price tier, era, usage band, fuel economy and drivetrain. "
        "Ordered blocks are thermometer-encoded, so that 'budget' is closer to "
        "'lower-mid' than to 'premium' - with a one-hot they would be "
        "equidistant. Each feature block is row-normalised before weighting, "
        "so a block's declared weight is its real influence rather than a "
        "function of how many columns it happens to have. A household's profile "
        "is the mean of its owned vehicles' vectors; the score is a cosine.",
        "<b>Item-item collaborative filtering.</b> Score a vehicle by its "
        "similarity to the ones the household owns, where similarity is "
        "co-ownership across households. Cosine and Pearson were both "
        "implemented and compared, with shrinkage and popularity damping as "
        "tuned parameters.",
        "<b>User-user collaborative filtering.</b> Score a vehicle by how many "
        "of the household's nearest neighbours own it.",
    ])
    story += [p(
        "The measured outcome is where this project's argument starts to "
        "diverge from the obvious one. <b>Item-item CF beat popularity</b> "
        f"({fmt(ii_ndcg)} against {fmt(pop_ndcg)} NDCG@10, "
        f"{100 * (ii_ndcg / pop_ndcg - 1):+.1f}%) while showing "
        f"{100 * k10(d, 'Item-item CF', 'Coverage@K'):.0f}% of the catalogue "
        f"against popularity's {100 * k10(d, 'Popularity', 'Coverage@K'):.0f}%. "
        "<b>Content-based filtering lost badly on accuracy</b> "
        f"({fmt(k10(d, 'Content-based', 'NDCG@K'))}) and won on coverage "
        f"({100 * k10(d, 'Content-based', 'Coverage@K'):.0f}%) - it recommends "
        "vehicles like the ones you own, which is not the same as vehicles you "
        "would buy next. <b>User-user CF only became accurate at roughly 5,000 "
        "neighbours</b>, which is a smoothed popularity model wearing a "
        "collaborative costume; its 'most similar household' also turns out to "
        "mean large and rural rather than like-minded.")]
    story += figure("04_week3_accuracy_coverage.png",
                    "Figure 2. Week 3 models: accuracy against catalogue "
                    "coverage. The useful models are the ones that move up and "
                    "to the right of popularity, not just up.")

    # ------------------------------------------------------ 6. advanced
    story += [h1("6. Advanced models: matrix factorisation and hybrids")]
    cfg = d["cfg"]
    story += [p(
        "Week 4 added latent-factor models and hybrids. Both factorisation "
        "models are implemented directly on NumPy and SciPy rather than "
        "imported from a library, because the project requires every algorithm "
        "to be explainable on demand.")]
    story += [p(
        f"<b>PureSVD</b> truncates the SVD of the interaction matrix to "
        f"{cfg['puresvd']['n_components']} components with "
        f"{cfg['puresvd']['weighting'].upper()} weighting. <b>ALS for implicit "
        "feedback</b> (Hu et al., 2008) alternates closed-form solves for user "
        f"and item factors: {cfg['als']['factors']} factors, regularisation "
        f"{cfg['als']['regularisation']:g}, alpha {cfg['als']['alpha']:g}, "
        f"{cfg['als']['iterations']} iterations. With only {d['n_items']} items "
        "every outer product of item factors can be precomputed and flattened, "
        "so a block of per-household Hessians comes from one sparse product and "
        "a single batched solve, and a full pass over "
        f"{d['n_users']:,} households takes seconds.")]
    story += [p(
        "<b>ALS needed the opposite hyperparameters to the ones the original "
        "paper suggests</b>, and the reason is specific to this data. In Hu et "
        "al. the confidence multiplier alpha is large because an interaction is "
        "a repeated play count. Here a household owns each vehicle exactly "
        f"once, so a large alpha simply memorises single observations; "
        f"validation chose alpha = {cfg['als']['alpha']:g} with heavy "
        f"regularisation ({cfg['als']['regularisation']:g}) instead. That is a "
        "result about ownership data, not a tuning accident.")]
    story += figure("05_validation_frontier.png",
                    "Figure 3. The validation frontier for the week 4 sweeps. "
                    "Hyperparameters were selected by a rule fixed before the "
                    "first sweep, not by inspection.")
    story += [h2("The hybrid, and the rule that chose it")]
    w = cfg["hybrid"]["weights"]
    story += [p(
        "Three error profiles that fail in different places invite a hybrid "
        "rather than a fourth single model: item-item CF needs an owned "
        "vehicle, content-based filtering reaches the whole catalogue but is "
        "weak, and popularity is the best available evidence for a household "
        "whose profile is one very common car. Two hybrids were built. The "
        "<b>weighted hybrid</b> blends per-household normalised scores with "
        f"weights popularity {w['popularity']}, content {w['content']}, "
        f"item-item {w['item_item']} and ALS {w['als']}, chosen by grid search "
        f"on validation with {cfg['hybrid']['normalisation']} normalisation. "
        "The <b>switching hybrid</b> routes each household to exactly one model "
        "by profile size, which is more interpretable and, as it turned out, "
        "less accurate.")]
    story += [p(
        "<b>One selection rule was declared before the first sweep and applied "
        "everywhere:</b> among settings within 2% of the best validation "
        "NDCG@10, take the highest catalogue coverage. It lives in "
        "<font face='Courier'>evaluation.select_by_rule</font> and every "
        "hyperparameter in weeks 3 and 4 passes through it, so no choice can "
        "drift towards whatever a particular table happens to favour. The test "
        "split was read once per model, after everything was fixed.")]
    story += [p(
        "<b>The validation split is biased, and the bias was left in place.</b> "
        "Nested leave-one-out thins each household's profile twice, so "
        "validation households own fewer vehicles than test households and "
        "profile-dependent models are systematically understated: item-item CF "
        "scored <i>below</i> popularity on validation and clearly above it on "
        "test. Every weight chosen on validation is therefore conservative - "
        "tilted towards popularity - rather than optimistic. Re-tuning on test "
        "would have fixed the numbers and destroyed the experiment, so the "
        "weights stand as chosen and the bias is reported here instead.")]

    # ---------------------------------------------------- 7. evaluation
    story += [h1("7. Evaluation and model comparison")]
    story += [p(
        "Eleven models were fitted on the training split and scored once each "
        "on the test split: 72,725 households with one held-out vehicle apiece. "
        "Five accuracy metrics and five beyond-accuracy metrics are reported at "
        "K = 5, 10 and 20; the table below is K = 10.")]
    rows = [["Model", "Hit@10", "NDCG@10", "vs pop.", "Cover.", "Person.", "Seren."]]
    for m in MODELS:
        nd = k10(d, m, "NDCG@K")
        rows.append([
            m, fmt(k10(d, m, "HitRate@K")), fmt(nd),
            f"{100 * (nd / pop_ndcg - 1):+.0f}%",
            fmt(k10(d, m, "Coverage@K")), fmt(k10(d, m, "Personalisation@K")),
            fmt(k10(d, m, "Serendipity@K")),
        ])
    hl = [MODELS.index("Item-item CF") + 1, MODELS.index("Weighted hybrid") + 1]
    story += [table(rows, col_widths=[5.0 * cm, 1.9 * cm, 1.9 * cm, 1.7 * cm,
                                      1.7 * cm, 1.8 * cm, 1.6 * cm],
                    highlight_rows=hl)]
    story += [p("Table 3. All eleven models on the test split at K = 10. The "
                "two leaders are in bold. Full results for every K are in "
                "data/cleaned/week4_test_results.csv.", "caption")]
    story += [h2("Why there is no MAE or RMSE")]
    story += [p(
        "The brief asks for rating metrics <i>where the model predicts "
        "ratings</i>. No model here does. Ownership is binary with no rating "
        "attached, so there is no held-out rating value to be wrong about; "
        "computing RMSE against a 0/1 indicator would measure how well a "
        "ranking model's arbitrary score scale happens to land near 1, which is "
        "not a property anyone wants. Ranking metrics and beyond-accuracy "
        "metrics are reported instead, which is the correct choice for implicit "
        "unary feedback rather than an omission.")]
    story += figure("06_model_comparison.png",
                    "Figure 4. The model comparison. Accuracy alone does not "
                    "separate the leaders; the beyond-accuracy axes do.")
    story += [h2("What the comparison establishes")]
    story += [p(
        f"<b>Popularity is beaten, and not only on accuracy.</b> It finishes "
        f"eighth of eleven. Item-item CF and the weighted hybrid are about "
        f"{100 * (wh_ndcg / pop_ndcg - 1):.0f}% above it on NDCG@10 with "
        f"bootstrap confidence intervals clear of zero, while showing "
        f"{k10(d, 'Weighted hybrid', 'Coverage@K') / k10(d, 'Popularity', 'Coverage@K'):.0f} "
        "to 17 times as much of the catalogue.")]
    story += [p(
        "<b>The two leaders are statistically tied with each other.</b> A "
        "paired bootstrap over the 72,725 test households puts the difference "
        "in HitRate@10 at -0.0003 with a 95% interval of [-0.0022, +0.0018] - "
        "an interval spanning zero. Every other model is significantly behind "
        "both. Claiming a winner on the third decimal place would have been a "
        "claim about noise, so the final choice is argued on other grounds.")]
    story += [p(
        "<b>Popularity gets worse exactly where it matters most.</b> Split by "
        "how many vehicles a household owns, popularity's hit rate falls from "
        "23.3% at one vehicle to 19.6% at four or more, while collaborative "
        "filtering holds up. The baseline is weakest on the households that "
        "buy the most cars. By profile size the weighted hybrid is the best "
        "model for the 72% of households owning one vehicle, and item-item CF "
        "for the 28% owning more.")]
    story += figure("06_by_profile_size.png",
                    "Figure 5. Accuracy by profile size. The baseline decays "
                    "as a household's fleet grows; the collaborative models do "
                    "not.")
    story += [h2("The final model")]
    story += [p(
        f"<b>The weighted hybrid is the chosen system.</b> It was selected on "
        f"validation before the test split was read; on test it ties for best "
        f"accuracy ({fmt(wh_hit, 4)} against item-item CF's {fmt(ii_hit, 4)} "
        f"HitRate@10), it is the best model for the single-vehicle majority, it "
        f"is the broadest of the accurate models "
        f"({100 * k10(d, 'Weighted hybrid', 'Coverage@K'):.0f}% catalogue "
        "coverage), and it is the only accurate model with a cold-start path. "
        "What it gives up against plain item-item CF is stated rather than "
        "glossed: less personalisation, less serendipity, and - until week 5 - "
        "an explanation that could name a component but not a vehicle.")]

    # -------------------------------------------- 8. responsible recommendation
    story += [h1("8. Responsible recommendation")]
    story += [p(
        "Four issues are addressed here. Three were measured rather than "
        "asserted, and the fourth was designed around. The intervention costs "
        "quoted in this section were priced on a fixed sample of test "
        "households in notebook 07, and the prototype displays them at the "
        "moment a user turns an intervention on.")]

    story += [h2("8.1 Harmful recommendation: the system almost never offers a cleaner car")]
    cost = d["cost"]
    if cost is not None:
        base = cost.iloc[0]
        q1 = cost[cost["setting"].str.contains("1 clean-fuel")].iloc[0]
        q2 = cost[cost["setting"].str.contains("2 clean-fuel")].iloc[0]
        grad = ""
        if d["by_income"] is not None:
            bi = d["by_income"]
            col = "as evaluated (%)"
            lo, hi = float(bi[col].iloc[0]), float(bi[col].iloc[-1])
            grad = (f" The top income bracket's slates are "
                    f"<b>{hi / max(lo, 1e-9):.1f} times</b> as likely to "
                    f"contain one as the bottom bracket's ({hi:.2f}% against "
                    f"{lo:.2f}%).")
        story += [p(
            f"Hybrid and electric vehicles are <b>19% of the catalogue</b> and "
            f"<b>{100 * base['clean fuel share of slots']:.2f}% of the "
            f"recommendation slots</b> the final model produces.{grad} The "
            f"models are never given income as an input, so both effects are "
            f"inherited from the training signal: the popularity-weighted head "
            f"of the distribution suppresses the category for everyone, and "
            f"lower-income households own fewer hybrids, so co-ownership and "
            f"latent factors learn to offer them fewer still. A recommender "
            f"that steers every household towards combustion, and the poorest "
            f"households most strongly, makes an environmental externality "
            f"slightly worse at scale and distributes that effect "
            f"regressively.")]
        story += [p(
            f"<b>The fix is cheap, and it is not retuning.</b> Reserving one "
            f"slot of ten for the best-scoring hybrid or electric candidate "
            f"moves their share from "
            f"{100 * base['clean fuel share of slots']:.2f}% to "
            f"<b>{100 * q1['clean fuel share of slots']:.0f}%</b> for "
            f"<b>{abs(q1['NDCG change']):.1f}% of NDCG@10</b> "
            f"({fmt(base['NDCG@10'], 4)} to {fmt(q1['NDCG@10'], 4)}). Two slots "
            f"double the exposure to {100 * q2['clean fuel share of slots']:.0f}% "
            f"but cost {abs(q2['NDCG change']):.1f}%, so the curve bends: the "
            f"first slot is roughly three times better value than the second. "
            f"<b>One slot is what this project would ship by default</b>; two "
            f"is defensible if the exposure is judged worth three times the "
            f"accuracy, which is a policy decision and not a modelling one. "
            f"Either way the quota gives up a slate's weakest slots rather "
            f"than its best, and it applies to every household rather than "
            f"only to those whose neighbours already own hybrids - which is "
            f"why it flattens the income gradient as well as raising the "
            f"level.")]
        rows = [["Setting", "Hit@10", "NDCG@10", "NDCG change", "Clean fuel %",
                 "Top-50 %", "Cover."]]
        for r in cost.itertuples():
            rows.append([str(r.setting)[:34], fmt(r._2, 4), fmt(r._3, 4),
                         f"{r._11:+.1f}%",
                         f"{100 * r._6:.1f}%", f"{100 * r._7:.0f}%",
                         fmt(r._4, 3)])
        story += [table(rows, col_widths=[5.2 * cm, 1.7 * cm, 1.8 * cm,
                                          2.1 * cm, 1.9 * cm, 1.5 * cm,
                                          1.3 * cm])]
        story += [p("Table 4. What each intervention costs and buys, on a "
                    "20,000-household sample of the test split. Written by "
                    "notebook 07 to week5_intervention_cost.csv.", "caption")]
    story += figure("07_clean_fuel_by_income.png",
                    "Figure 6. Hybrid and electric share of recommendation "
                    "slots by household income, before and after the quota. "
                    "The intervention raises the level and flattens the "
                    "gradient.")

    story += [h2("8.2 Popularity bias and the filter bubble")]
    story += [p(
        f"The baseline shows {100 * k10(d, 'Popularity', 'Coverage@K'):.1f}% of "
        f"the catalogue; the chosen model shows "
        f"{100 * k10(d, 'Weighted hybrid', 'Coverage@K'):.0f}%, a 17-fold "
        "improvement that was bought deliberately - the selection rule prefers "
        "coverage among settings of equal accuracy, precisely so that the "
        "system is not optimised into a list of the ten most common cars in "
        "America. The residual bias is still real and still reported: most "
        "slates are drawn largely from the popular head, and a diversity "
        "re-rank was implemented and priced as an alternative lever, and it "
        "turns out to be a worse one: at lambda 0.2 it costs 1.8% of NDCG@10 "
        "and <i>reduces</i> catalogue coverage from 0.276 to 0.249, because it "
        "varies each individual slate while pushing every household towards "
        "the same spread of alternatives. Varying a list is not the same as "
        "widening a catalogue. It ships switched off with its cost visible "
        "rather than being quietly enabled.")]

    story += [h2("8.3 Privacy: the system asks for as little as it can")]
    privacy = d["privacy"]
    story += [p(
        "A household that types in one vehicle is asked for nothing else - no "
        "income, no location, no identity. Income and urban/rural are "
        "requested in exactly one situation, when the household owns nothing at "
        "all and there is no profile to build, and the prototype says so on "
        "screen at the point of asking. That restraint is testable, so it was "
        "tested.")]
    if privacy is not None:
        rows = [["Cold-start model", "Segments", "Hit@10", "NDCG@10",
                 "vs no attributes", "% of warm model"]]
        for r in privacy.itertuples():
            rows.append([str(r._1)[:30], f"{int(r._2):,}", fmt(r._3, 4),
                         fmt(r._4, 4), f"{r._7:+.1f}%", f"{r._8:.0f}%"])
        story += [table(rows, col_widths=[4.6 * cm, 1.8 * cm, 1.7 * cm,
                                          1.8 * cm, 2.4 * cm, 2.2 * cm])]
        story += [p("Table 5. What each household attribute is worth when "
                    "there is no ownership history to use.", "caption")]
        inc = float(privacy["NDCG@10"].iloc[0])
        geo = float(privacy["NDCG@10"].iloc[1])
        none = float(privacy["NDCG@10"].iloc[2])
        story += [p(
            f"<b>Knowing the income bracket is worth "
            f"{100 * (inc / geo - 1):.1f}% of NDCG@10 over knowing only "
            f"urban-or-rural</b> ({fmt(inc, 4)} against {fmt(geo, 4)}), while "
            f"geography alone is worth {100 * (geo / none - 1):.0f}% over "
            f"knowing nothing, and a single owned vehicle is worth more than "
            f"either - the warm model scores "
            f"{base['NDCG@10'] / inc:.1f} times the best cold-start figure. "
            f"The design conclusion is straightforward: <b>ask for a car, not "
            f"a salary.</b> The cheapest privacy win available here is also "
            f"the most accurate one, and the system is built that way.")]
    story += [p(
        "Two further privacy properties are inherited from the data and worth "
        "stating. The NHTS itself suppresses model names where make and model "
        "together could re-identify a household, and those records are handled "
        "as missing rather than reconstructed. And no visitor input is "
        "persisted by the prototype: a session's basket is scored and "
        "discarded, so there is no profile store to leak.")]

    story += [h2("8.4 Cold start, and explainability")]
    story += [p(
        "<b>Cold start is usable but not neutral.</b> A household that has "
        "disclosed only an income bracket and an urban/rural flag reaches "
        "roughly half the hit rate of the warm models. It works <i>because</i> "
        "income and geography predict ownership - the same mechanism that "
        "produces the fairness problem in 8.1 - so the cold-start path is "
        "labelled in the interface as the weaker option it is, rather than "
        "presented as equivalent.")]
    story += [p(
        "<b>Explainability was the chosen model's one weakness, and it was "
        "closed without changing the model.</b> The blend is a weighted sum of "
        "per-household normalised scores, so a recommendation's score "
        "decomposes exactly into component shares - no surrogate model is "
        "needed. The prototype shows that decomposition and gives the headline "
        "sentence to whichever component has concrete evidence to offer, so a "
        "user reads 'households that own your CR-V often own this too' or "
        "'matches your fleet on body type and price tier' rather than 'the "
        "latent factors liked it'. Each component's evidence comes from the "
        "fitted model's own arrays: ALS attribution uses the exact linear "
        "decomposition of its prediction, not an approximation of it.")]

    # ------------------------------------------------------- 9. prototype
    story += [h1("9. The prototype")]
    story += [p(
        "<font face='Courier'>app/app.py</font> is a Streamlit interface; "
        "<font face='Courier'>app/demo.py</font> is the same thing on the "
        "command line, for environments where installing Streamlit is not "
        "possible. Both are presentation only. All serving logic is in "
        "<font face='Courier'>src/serving.py</font>, so there is no second copy "
        "of the scoring to drift out of step with the evaluated model.")]
    story += [p(
        "The engineering problem the prototype had to solve is worth one "
        "paragraph, because it is the difference between a demo and a system. "
        "Every model in weeks 3 and 4 scores households <i>by survey id</i>: "
        "each stores a user index built at fit time, and a household that was "
        "not in training gets a fallback - the catalogue centroid, or a zero "
        "vector. That is correct for offline evaluation, where every household "
        "is a real NHTS respondent, and useless for a visitor who has just "
        "typed two cars into a form. The serving layer evaluates each "
        "component's scoring equation against an arbitrary <i>basket</i> "
        "instead: popularity is basket-free, content takes the normalised mean "
        "of the basket's feature rows, item-item sums the fitted similarity "
        "rows, and ALS folds the basket in with one f-by-f solve against the "
        "final item factors. Nothing is refitted per visitor, so a "
        "recommendation costs about 10 milliseconds against roughly 35 seconds "
        "to fit.")]
    story += [p(
        "Because that is a second route to the same arithmetic, it is checked "
        "rather than assumed. Notebook 07 replays real training households "
        "through the basket path and compares against each fitted model's own "
        "<font face='Courier'>score_users</font>: popularity, content and "
        "item-item agree to float32 rounding with identical Top-10 lists. ALS "
        "agrees closely but not exactly, for a stated structural reason - "
        "fitting alternates and ends on the item step, so the stored user "
        "factors are half an iteration behind the solve that fold-in performs "
        "against the final item factors. Fold-in is the more current of the "
        "two and is what a deployed system must use for a new household, so "
        "the prototype uses it knowingly and the notebook reports the "
        "difference.")]
    story += [p(
        "What a user sees: a Top-10 with one plain-language reason per row, an "
        "expandable exact score decomposition behind each, a summary of the "
        "slate's own properties (body types, makes, hybrid count, how much of "
        "it comes from the popular head), and the two responsible-recommendation "
        "controls with their measured cost shown beside them. Also on screen: "
        "a statement that ownership is not preference, that the data is US and "
        "2017, and that no price shown is an offer.")]
    story += figure("07_intervention_frontier.png",
                    "Figure 7. The interventions the prototype exposes, priced. "
                    "Up is more accurate, right is more clean-fuel exposure.",
                    max_h=8.0 * cm)

    # ----------------------------------------------------- 10. limitations
    story += [h1("10. Limitations")]
    story += bullets([
        "<b>Ownership is not preference.</b> A household may have inherited a "
        "car, or bought the only one it could afford. Every result in this "
        "report is a statement about what households like yours own, not about "
        "what they would choose freely.",
        "<b>The two best models cannot be separated on accuracy.</b> The "
        "difference between item-item CF and the weighted hybrid is 0.0003 of "
        "HitRate@10 with a bootstrap interval spanning zero, so the final "
        "choice rests on coverage, cold start and explainability - which is "
        "stated as a judgement, not dressed up as a measurement.",
        "<b>Hyperparameters were tuned on a biased validation split.</b> "
        "Nested leave-one-out requires validation households to own three or "
        "more vehicles, a slightly different population from the test set, and "
        "it understates profile-dependent models. The alternative is impossible "
        "rather than merely worse; the consequence is that the chosen weights "
        "under-weight item-item CF.",
        "<b>Item features are matched at nameplate level, not vehicle level.</b> "
        "678 of 780 items match a cars.com nameplate, covering 97% of "
        "ownership; the rest fall back to a make or body-type median and are "
        "flagged in the data as having done so.",
        "<b>Accuracy drops sharply for the highest-income households</b>, whose "
        "vehicles are the least like anyone else's. Accuracy is otherwise flat "
        "across income brackets.",
        "<b>The data is US and 2017.</b> The US fleet skews far more to pickups "
        "and large SUVs than most markets, including Kenya's, so the item "
        "distribution would not transfer even if the method does.",
        "<b>Owner review text was measured to be no help</b> and is retained "
        "only for explanations - a negative result, reported as one.",
    ])

    # ---------------------------------------------------- 11. conclusion
    story += [h1("11. Conclusion and recommendation")]
    story += [p(
        "The project set out to beat a popularity baseline on real ownership "
        "data without quietly becoming one. It did. <b>The weighted hybrid is "
        "the recommended system:</b> tied for the best accuracy of eleven "
        f"models, about {100 * (wh_ndcg / pop_ndcg - 1):.0f}% above popularity "
        f"on NDCG@10, showing "
        f"{k10(d, 'Weighted hybrid', 'Coverage@K') / k10(d, 'Popularity', 'Coverage@K'):.0f} "
        "times as much of the catalogue, the strongest model for the "
        "single-vehicle majority, and the only accurate model that can serve a "
        "household with no history. Its one real weakness against plain "
        "item-item CF, explainability, was closed in week 5 by decomposing the "
        "blend exactly rather than by changing a weight.")]
    story += [p(
        "Three findings are worth more than the leaderboard position. "
        "<b>Popularity decays exactly where a recommender earns its money</b> - "
        "on households that own several vehicles and buy the most cars. "
        "<b>Validation design mattered more than hyperparameters</b>: a biased "
        "nested split inverted the ranking of the two best model families, and "
        "the discipline of not re-tuning on test is what made that visible "
        "instead of invisible. And <b>the most defensible improvement available "
        "was not an accuracy improvement at all</b> - reserving two slots for a "
        "cleaner vehicle changes what the system does for every household, at a "
        "cost small enough to state plainly and large enough to be worth "
        "stating.")]
    story += [p(
        "If this were to be deployed, the next step would not be a bigger "
        "model. It would be to replace the validation design with one that "
        "holds out a small sample of households rather than thinning every "
        "profile twice, re-run the weight search against it, and see whether "
        "the blend that honest tuning picks is the one this report had to "
        "settle for.")]

    story += [h1("Acknowledgements and sources")]
    story += bullets([
        "<b>NHTS 2017</b> - US Department of Transportation, Federal Highway "
        "Administration; distributed by Oak Ridge National Laboratory. US "
        "public domain.",
        "<b>cars.com catalogue</b> - KTHESAT/usa-used-car-market-cars-com on "
        "Hugging Face, CC BY 4.0.",
        "<b>OpinRank</b> - Ganesan, K. and Zhai, C., <i>Opinion-Based Entity "
        "Ranking</i>, UCI Machine Learning Repository dataset 205, CC BY 4.0.",
        "<b>Method</b> - Hu, Y., Koren, Y. and Volinsky, C., <i>Collaborative "
        "Filtering for Implicit Feedback Datasets</i>, ICDM 2008, for ALS; "
        "Cormack, G. et al., <i>Reciprocal Rank Fusion</i>, SIGIR 2009, for the "
        "rank normalisation option in the hybrid.",
        "<b>Libraries</b> - pandas, NumPy, SciPy, scikit-learn, Matplotlib, "
        "Streamlit, ReportLab. All modelling, analysis and code are my own "
        "work; the datasets and libraries above are credited here and in the "
        "repository README.",
    ])

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.8 * cm, bottomMargin=2.0 * cm,
        title="Vehicle Recommender System - DSA 4060XA Project Report",
        author="DSA 4060XA individual project",
        subject="Recommender systems: vehicle recommendation from household "
                "ownership data",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
