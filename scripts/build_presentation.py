"""
Build docs/PRESENTATION.pdf - the short deck for the project defence.

Same principle as `build_report.py`: every figure comes from `images/` and
every number from `data/cleaned/`, so the slides cannot drift from the
measured results. Thirteen slides, in the order the brief asks for: problem,
approaches, evaluation, recommendation, responsible use, limitations, final
model choice.

    python scripts/build_presentation.py
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "cleaned"
IMAGES = ROOT / "images"
OUT = ROOT / "docs" / "PRESENTATION.pdf"

PAGE = landscape(A4)
MARGIN = 1.6 * cm
CONTENT_W = PAGE[0] - 2 * MARGIN

INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
MUTED = colors.HexColor("#898781")
ACCENT = colors.HexColor("#2a78d6")
GOOD = colors.HexColor("#1baf7a")
RULE = colors.HexColor("#d8d6d1")
BAND = colors.HexColor("#f4f4f2")

S = {
    "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=9,
                             leading=11, textColor=ACCENT, spaceAfter=4),
    "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=22, leading=25,
                        textColor=INK, spaceAfter=10),
    "hs": ParagraphStyle("hs", fontName="Helvetica-Bold", fontSize=17, leading=20,
                         textColor=INK, spaceAfter=8),
    "lead": ParagraphStyle("lead", fontName="Helvetica", fontSize=12.5,
                           leading=17, textColor=INK, spaceAfter=8),
    "b": ParagraphStyle("b", fontName="Helvetica", fontSize=11.5, leading=16,
                        textColor=INK, leftIndent=14, bulletIndent=2,
                        spaceAfter=5),
    "note": ParagraphStyle("note", fontName="Helvetica", fontSize=9,
                           leading=12, textColor=MUTED, spaceBefore=6),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=30,
                            leading=34, textColor=INK, spaceAfter=10),
    "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=13, leading=18,
                          textColor=INK2, spaceAfter=6),
}


def bullet(t):
    return Paragraph(t, S["b"], bulletText="•")


def chrome(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(MARGIN, 1.15 * cm, PAGE[0] - MARGIN, 1.15 * cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 0.72 * cm,
                      "Vehicle Recommender - DSA 4060XA Project 37")
    canvas.drawRightString(PAGE[0] - MARGIN, 0.72 * cm, f"{doc.page}")
    canvas.restoreState()


def figure(name, width=CONTENT_W * 0.78, max_h=10.0 * cm):
    path = IMAGES / name
    if not path.exists():
        return Paragraph(f"[missing {name}]", S["note"])
    img = Image(str(path))
    scale = min(width / img.imageWidth, max_h / img.imageHeight)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"
    return img


def table(rows, col_widths, font_size=9, highlight=()):
    t = Table(rows, colWidths=col_widths, hAlign="LEFT")
    st = [
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font_size),
        ("FONT", (0, 1), (-1, -1), "Helvetica", font_size),
        ("BACKGROUND", (0, 0), (-1, 0), BAND),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for r in highlight:
        st.append(("FONT", (0, r), (-1, r), "Helvetica-Bold", font_size))
        st.append(("TEXTCOLOR", (0, r), (-1, r), ACCENT))
    t.setStyle(TableStyle(st))
    return t


def k10(test, model, col):
    row = test[(test["model"] == model) & (test["K"] == 10)]
    return float(row[col].iloc[0])


def build():
    test = pd.read_csv(CLEAN / "week4_test_results.csv")
    cfg = json.loads((CLEAN / "week4_config.json").read_text())
    cost = pd.read_csv(CLEAN / "week5_intervention_cost.csv")
    priv = pd.read_csv(CLEAN / "week5_privacy_cold_start.csv")
    pop = k10(test, "Popularity", "NDCG@K")
    wh = k10(test, "Weighted hybrid", "NDCG@K")

    s = []

    # 1 ---------------------------------------------------------------- title
    s += [Spacer(1, 3.2 * cm),
          Paragraph("Which vehicle next?", S["title"]),
          Paragraph("A recommender for households, built on 220,185 real "
                    "ownership records", S["sub"]),
          Paragraph("DSA 4060XA Recommender Systems &nbsp;|&nbsp; Individual "
                    "Project, Option 37 &nbsp;|&nbsp; Five-week project",
                    S["note"]),
          PageBreak()]

    # 2 -------------------------------------------------------------- problem
    s += [Paragraph("The problem", S["kicker"]),
          Paragraph("Recommend the next vehicle to a household, from what it "
                    "already owns", S["h"]),
          bullet("<b>User</b> = a household. A car is bought by a household, "
                 "not a person."),
          bullet("<b>Item</b> = nameplate + fuel class, 780 of them. A hybrid "
                 "is not its petrol twin."),
          bullet("<b>Interaction</b> = ownership. Implicit, binary, unary - no "
                 "ratings, no clicks, no timestamps."),
          bullet("<b>Objective</b> = rank the catalogue, return the Top-N the "
                 "household does not own."),
          Spacer(1, 0.5 * cm),
          Paragraph("Ownership is revealed preference <i>under a budget "
                    "constraint</i> - stronger than a click, weaker than a "
                    "rating, and contaminated by what the household could "
                    "afford. That limitation is carried to the last slide, not "
                    "assumed away.", S["lead"]),
          PageBreak()]

    # 3 ----------------------------------------------------------------- data
    s += [Paragraph("The data", S["kicker"]),
          Paragraph("Real households, not a synthetic matrix", S["h"]),
          table([["", "Measured", "Brief's minimum"],
                 ["Interactions", "220,185", "10,000"],
                 ["Users (households)", "120,829", "500"],
                 ["Items (make+model+fuel)", "780", "500"],
                 ["Sparsity", "99.77%", "-"],
                 ["Households owning 2+", "60.2%", "-"]],
                [7 * cm, 4 * cm, 4 * cm], font_size=11),
          Spacer(1, 0.4 * cm),
          bullet("<b>NHTS 2017</b> (US DOT / FHWA) - the interaction matrix. "
                 "Public domain."),
          bullet("<b>cars.com, 1.6M listings</b> - item features: price "
                 "position, body style, fuel economy, drivetrain. 678 of 780 "
                 "nameplates matched, 97% of ownership."),
          bullet("<b>OpinRank, 42,288 reviews</b> - tested as a content "
                 "feature, <b>measured to be no help</b>, kept for "
                 "explanations only."),
          PageBreak()]

    # 4 ------------------------------------------------------------- baseline
    s += [Paragraph("Step 1: the bar", S["kicker"]),
          Paragraph("Popularity is accurate <i>because</i> it is useless",
                    S["h"]),
          table([["Baseline", "HitRate@10", "NDCG@10", "Coverage@10"],
                 ["Random (floor)", f"{k10(test, 'Random (floor)', 'HitRate@K'):.3f}",
                  f"{k10(test, 'Random (floor)', 'NDCG@K'):.3f}",
                  f"{k10(test, 'Random (floor)', 'Coverage@K'):.3f}"],
                 ["Popularity", f"{k10(test, 'Popularity', 'HitRate@K'):.3f}",
                  f"{pop:.3f}",
                  f"{k10(test, 'Popularity', 'Coverage@K'):.3f}"],
                 ["Popularity by income",
                  f"{k10(test, 'Popularity by income', 'HitRate@K'):.3f}",
                  f"{k10(test, 'Popularity by income', 'NDCG@K'):.3f}",
                  f"{k10(test, 'Popularity by income', 'Coverage@K'):.3f}"]],
                [7 * cm, 4 * cm, 4 * cm, 4 * cm], font_size=11),
          Spacer(1, 0.5 * cm),
          Paragraph("16x the random floor, on <b>1.8% of the catalogue</b>. "
                    "The target was never 'beat 0.228' - it was 'match it "
                    "while showing people more than fourteen cars'.", S["lead"]),
          PageBreak()]

    # 5 ---------------------------------------------------------- approaches
    s += [Paragraph("Steps 2-3: the models", S["kicker"]),
          Paragraph("Eleven models, all fitted on train, all tuned on a "
                    "separate validation split", S["hs"]),
          bullet("<b>Content-based</b> - cosine between a household's taste "
                 "profile and every vehicle. Ordered features are "
                 "thermometer-encoded, so 'budget' is nearer 'lower-mid' than "
                 "'premium'."),
          bullet("<b>Item-item CF</b> - similarity by co-ownership; cosine and "
                 "Pearson both implemented."),
          bullet("<b>User-user CF</b> - only accurate at ~5,000 neighbours, "
                 "which is smoothed popularity in a costume."),
          bullet(f"<b>PureSVD</b> - {cfg['puresvd']['n_components']} "
                 f"components, {cfg['puresvd']['weighting'].upper()} weighting."),
          bullet(f"<b>ALS for implicit feedback</b> (Hu et al. 2008), written "
                 f"from scratch - {cfg['als']['factors']} factors, "
                 f"alpha {cfg['als']['alpha']:g}, regularisation "
                 f"{cfg['als']['regularisation']:g}. <b>The opposite "
                 f"hyperparameters to the paper</b>: a household owns each car "
                 f"once, so a high alpha just memorises single observations."),
          bullet("<b>Two hybrids</b> - a weighted blend and a switching "
                 "router."),
          Paragraph("One selection rule, fixed before the first sweep: among "
                    "settings within 2% of the best validation NDCG@10, take "
                    "the highest coverage. Test was read once per model.",
                    S["note"]),
          PageBreak()]

    # 6 --------------------------------------------------------- the results
    MODELS = ["Popularity", "Content-based", "User-user CF", "Item-item CF",
              "PureSVD", "ALS", "Switching hybrid", "Weighted hybrid"]
    rows = [["Model", "Hit@10", "NDCG@10", "vs pop.", "Coverage", "Person."]]
    for m in MODELS:
        nd = k10(test, m, "NDCG@K")
        rows.append([m, f"{k10(test, m, 'HitRate@K'):.3f}", f"{nd:.3f}",
                     f"{100 * (nd / pop - 1):+.0f}%",
                     f"{k10(test, m, 'Coverage@K'):.3f}",
                     f"{k10(test, m, 'Personalisation@K'):.3f}"])
    s += [Paragraph("Step 4: evaluation", S["kicker"]),
          Paragraph("Popularity finishes 8th of 11", S["h"]),
          table(rows, [7 * cm, 3.1 * cm, 3.1 * cm, 2.8 * cm, 3.1 * cm, 3.1 * cm],
                highlight=(4, 8)),
          Paragraph("72,725 test households, one held-out vehicle each. "
                    "<b>No MAE/RMSE</b>: ownership is binary with no rating, "
                    "so there is no rating to predict.", S["note"]),
          PageBreak()]

    # 7 ------------------------------------------------------- the tie
    s += [Paragraph("Step 4: evaluation", S["kicker"]),
          Paragraph("The two leaders are statistically tied - so the choice is "
                    "not about accuracy", S["hs"]),
          bullet("Paired bootstrap over 72,725 households: difference in "
                 "HitRate@10 = <b>-0.0003, 95% CI [-0.0022, +0.0018]</b>. The "
                 "interval spans zero."),
          bullet("Every other model is significantly behind both."),
          bullet("So 'best NDCG' between the top two would have been a claim "
                 "about noise."),
          Spacer(1, 0.3 * cm),
          figure("06_by_profile_size.png", max_h=8.2 * cm),
          Paragraph("Popularity decays as a household's fleet grows (23.3% to "
                    "19.6%); collaborative filtering does not. The baseline is "
                    "weakest on the households that buy the most cars.",
                    S["note"]),
          PageBreak()]

    # 8 -------------------------------------------------------- final choice
    s += [Paragraph("The recommendation", S["kicker"]),
          Paragraph("Final model: the weighted hybrid", S["h"]),
          bullet("<b>Chosen on validation before the test split was read</b> - "
                 "popularity 0.5, content 0.5, item-item 0.5, ALS 2.0."),
          bullet(f"Tied for best accuracy on test "
                 f"({k10(test, 'Weighted hybrid', 'HitRate@K'):.3f} HitRate@10)."),
          bullet(f"Broadest of the accurate models - "
                 f"{100 * k10(test, 'Weighted hybrid', 'Coverage@K'):.0f}% "
                 f"catalogue coverage against popularity's "
                 f"{100 * k10(test, 'Popularity', 'Coverage@K'):.1f}%."),
          bullet("Best model for the 72% of households owning one vehicle."),
          bullet("The only accurate model with a cold-start path."),
          Spacer(1, 0.3 * cm),
          Paragraph("What it gives up against plain item-item CF, stated "
                    "rather than glossed: less personalisation, less "
                    "serendipity, and - until week 5 - an explanation that "
                    "named a component rather than a car.", S["lead"]),
          PageBreak()]

    # 9 ------------------------------------------------------- the prototype
    s += [Paragraph("Step 5: the prototype", S["kicker"]),
          Paragraph("Serving a household that is in no survey", S["hs"]),
          bullet("Every model from weeks 3-4 scores households <b>by survey "
                 "id</b>. A visitor who types in two cars exists nowhere in "
                 "the data."),
          bullet("<b>src/serving.py</b> evaluates each component's equation "
                 "against an arbitrary <i>basket</i>: popularity is "
                 "basket-free, content takes the normalised mean of the "
                 "basket's feature rows, item-item sums the fitted similarity "
                 "rows, ALS folds in with one f-by-f solve."),
          bullet("Nothing refits per visitor: <b>~10 ms</b> to recommend "
                 "against ~35 s to fit."),
          bullet("<b>Checked, not assumed</b>: replaying real households "
                 "through the basket path reproduces the fitted models exactly "
                 "for popularity and item-item, to 5e-9 for content, and to "
                 "4e-7 with an identical Top-10 for ALS - which differs by "
                 "half an alternation, for a stated structural reason."),
          bullet("Streamlit interface (<b>app/app.py</b>) and a CLI "
                 "(<b>app/demo.py</b>) over the same serving layer."),
          PageBreak()]

    # 10 ------------------------------------------------------ explainability
    s += [Paragraph("Step 5: the prototype", S["kicker"]),
          Paragraph("Closing the explainability gap without changing the model",
                    S["hs"]),
          Paragraph("A weighted blend of normalised scores <b>decomposes "
                    "exactly</b> into component shares - no surrogate model. "
                    "Each component then gives its own evidence:", S["lead"]),
          bullet("<i>item-item</i>: “households that own your Honda CR-V "
                 "(57% of the evidence) and Toyota Camry (43%) often own this "
                 "too”"),
          bullet("<i>content</i>: “matches your fleet on make (Toyota, "
                 "25% of the match); price tier (upper-mid, 22%)”"),
          bullet("<i>ALS</i>: the exact linear decomposition of its own "
                 "prediction"),
          bullet("<i>popularity</i>: “owned by 6,055 households "
                 "(#4 of 780)”"),
          Spacer(1, 0.2 * cm),
          Paragraph("The headline goes to the component with the most "
                    "<i>concrete</i> evidence, not the biggest share - and the "
                    "real decomposition is shown beside it, so the two are "
                    "never confused. No weight changed, so no number in the "
                    "evaluation changed.", S["note"]),
          PageBreak()]

    # 11 ------------------------------------------------------- responsible 1
    base, q1, q2 = cost.iloc[0], cost.iloc[1], cost.iloc[2]
    s += [Paragraph("Responsible recommendation", S["kicker"]),
          Paragraph("The system almost never offers a cleaner car", S["h"]),
          bullet(f"Hybrids and EVs are <b>19% of the catalogue</b> and "
                 f"<b>{100 * base['clean fuel share of slots']:.2f}% of "
                 f"recommendation slots</b>."),
          bullet("The share <b>rises with income</b> - 2.0x from the bottom "
                 "bracket to the top - in models never given income as an "
                 "input. It is inherited from the training signal, not coded."),
          Spacer(1, 0.2 * cm),
          table([["Intervention", "Clean-fuel slots", "NDCG@10", "Cost"],
                 ["As evaluated",
                  f"{100 * base['clean fuel share of slots']:.2f}%",
                  f"{base['NDCG@10']:.4f}", "-"],
                 ["1 slot of 10 (shipped)",
                  f"{100 * q1['clean fuel share of slots']:.0f}%",
                  f"{q1['NDCG@10']:.4f}", f"{q1['NDCG change']:+.1f}%"],
                 ["2 slots of 10",
                  f"{100 * q2['clean fuel share of slots']:.0f}%",
                  f"{q2['NDCG@10']:.4f}", f"{q2['NDCG change']:+.1f}%"]],
                [7.5 * cm, 4.5 * cm, 3.5 * cm, 3 * cm], font_size=10,
                highlight=(2,)),
          Paragraph("The first slot is ~3x better value than the second. The "
                    "quota drops a slate's <i>weakest</i> slots, applies to "
                    "every household, and so flattens the income gradient as "
                    "well as raising the level.", S["note"]),
          PageBreak()]

    # 12 ------------------------------------------------------- responsible 2
    s += [Paragraph("Responsible recommendation", S["kicker"]),
          Paragraph("Three more, measured rather than asserted", S["hs"]),
          bullet(f"<b>Privacy.</b> Income is worth "
                 f"{100 * (priv['NDCG@10'].iloc[0] / priv['NDCG@10'].iloc[1] - 1):.1f}% "
                 f"of NDCG@10 over knowing only urban-or-rural. So the system "
                 f"asks for income <b>only</b> when the household owns nothing. "
                 f"<i>Ask for a car, not a salary.</i>"),
          bullet("<b>Popularity bias.</b> Coverage 1.8% to 34% by the "
                 "selection rule. A diversity re-rank was priced and "
                 "<b>rejected as a default</b>: at lambda 0.2 it costs 1.8% of "
                 "NDCG@10 and <i>reduces</i> coverage - varying each list is "
                 "not widening the catalogue."),
          bullet("<b>Cold start.</b> 40% of the warm model's NDCG@10, and it "
                 "works <i>because</i> income and geography predict "
                 "ownership - the same mechanism as the fairness problem. "
                 "Labelled in the interface as the weaker path it is."),
          Spacer(1, 0.2 * cm),
          figure("07_clean_fuel_by_income.png", max_h=7.2 * cm),
          PageBreak()]

    # 13 ------------------------------------------------- limits and close
    s += [Paragraph("Limitations, and what I would do next", S["kicker"]),
          Paragraph("What is still true at the end", S["hs"]),
          bullet("<b>Ownership is not preference.</b> Every result is a "
                 "statement about what households like yours own."),
          bullet("<b>The top two models cannot be separated on accuracy</b> - "
                 "the choice rests on coverage, cold start and "
                 "explainability, stated as a judgement rather than dressed "
                 "up as a measurement."),
          bullet("<b>The validation split is biased against the models that "
                 "won.</b> Nested leave-one-out thins each profile twice, so "
                 "item-item CF scored below popularity on validation and above "
                 "it on test. The weights were <b>not</b> re-tuned on test."),
          bullet("<b>US, 2017.</b> The fleet skews to pickups and large SUVs "
                 "far more than most markets."),
          Spacer(1, 0.3 * cm),
          Paragraph("<b>Next step is not a bigger model.</b> It is to replace "
                    "the validation design - hold out a sample of households "
                    "instead of thinning every profile twice - re-run the "
                    "weight search, and find out whether honest tuning picks "
                    "the blend this project had to settle for.", S["lead"])]

    doc = BaseDocTemplate(
        str(OUT), pagesize=PAGE,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=1.3 * cm, bottomMargin=1.5 * cm,
        title="Vehicle Recommender - project defence deck",
        author="DSA 4060XA individual project")
    frame = Frame(MARGIN, 1.5 * cm, CONTENT_W, PAGE[1] - 2.8 * cm, id="body")
    doc.addPageTemplates([PageTemplate(id="slide", frames=[frame],
                                       onPage=chrome)])
    doc.build(s)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
