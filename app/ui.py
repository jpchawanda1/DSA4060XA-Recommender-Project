"""
Presentation helpers for `app/app.py`: the stylesheet and the HTML for the page.

Nothing here scores, ranks or explains anything. Every number and sentence it
draws is handed in from `VehicleAdvisor` (or from the measured cost table), so
there is still no second copy of the model's logic in the interface. The one
liberty taken with the model's wording is `short_reason`, which trims a
headline sentence for the card; the full sentence, with every percentage, is
still shown under "Why this?" and returned unchanged by the API.

Colour. The score bar on each card splits one score into the four components
of the weighted hybrid. Each component keeps one colour for the whole app - the
colour follows the component, never its rank on a given card - using the first
four slots of a validated categorical palette, in a fixed order. Both modes
passed `validate_palette` (lightness band, chroma floor, colour-vision-
deficiency separation between neighbours, normal-vision floor) against the
surfaces Streamlit 1.68 renders on, white and #171614. Three light-mode
colours sit under 3:1 contrast on white, which the method allows only when the
figures are also printed: every bar here has its percentages printed beside it
(swatch and number, in the legend's order), the component names are in the
legend (sidebar, and above the list on a phone) and in the bar's tooltip and
aria-label, and the exact
table is one click away.
"""

from __future__ import annotations

import html
import re

import pandas as pd

# Component order is the model's own (src/serving.py::COMPONENT_ORDER); it is
# repeated here as a tuple of keys only so this module has no import of `src`.
COMPONENTS = ("popularity", "content", "item_item", "als")

SHORT_NAMES = {
    "popularity": "Popularity",
    "content": "Fleet similarity",
    "item_item": "Co-owners",
    "als": "Taste factors",
}

# Slots 1-4 of the validated categorical palette, fixed order.
PALETTE = {
    "light": {"popularity": "#257de0", "content": "#f47230",
              "item_item": "#00b894", "als": "#f2a600"},
    "dark":  {"popularity": "#338ced", "content": "#e76624",
              "item_item": "#00a888", "als": "#d28e05"},
}

ACCENT = "#6a4ce2"     # also the theme's primaryColor in .streamlit/config.toml


def esc(value) -> str:
    return html.escape(str(value), quote=True)


# --------------------------------------------------------------------------
# Stylesheet
# --------------------------------------------------------------------------

def _vars(mode: str) -> str:
    p = PALETTE[mode]
    return (f"--vc-pop:{p['popularity']};--vc-content:{p['content']};"
            f"--vc-item:{p['item_item']};--vc-als:{p['als']};")


def stylesheet(theme_type: str | None = None) -> str:
    """
    CSS for the whole page.

    Neutral colours are derived from the surrounding text colour, so they work
    on a light or a dark page without a second set of values. Only the four
    series colours need to know which mode they are in. Streamlit tells us when
    it can (`st.context.theme.type`); when it cannot, the operating system's
    preference decides.
    """
    forced = ""
    if theme_type in ("light", "dark"):
        forced = f":root{{{_vars(theme_type)}}}"
    return f"""
<style>
:root {{ --vc-accent:{ACCENT}; {_vars('light')} }}
@media (prefers-color-scheme: dark) {{ :root {{ {_vars('dark')} }} }}
{forced}
:root {{
  --vc-line: color-mix(in srgb, currentColor 18%, transparent);
  --vc-wash: color-mix(in srgb, currentColor 6%, transparent);
}}

[data-testid="stMainBlockContainer"] {{ max-width: 780px; padding-top: 3.2rem; }}

/* ---- header --------------------------------------------------------- */
.vc-hero {{ margin: 0 0 1.1rem 0; }}
.vc-hero h1.vc-h1 {{ font-size:2.1rem; line-height:1.1; letter-spacing:-.025em;
  font-weight:800; margin:0; padding:0; }}
.vc-lead {{ font-size:1.02rem; opacity:.68; margin:.3rem 0 0 0; }}

/* ---- list heading ---------------------------------------------------- */
.vc-h2 {{ font-size:1.25rem; font-weight:750; letter-spacing:-.01em; line-height:1.2; }}
.vc-sub {{ font-size:.88rem; opacity:.66; margin-top:.2rem; }}
.vc-legend {{ display:flex; flex-wrap:wrap; gap:.2rem 1rem; font-size:.8rem;
  opacity:.82; margin:.55rem 0 .7rem 0; }}
/* The key lives in the sidebar; above the list it is only for a phone, where
   the sidebar is folded away. */
.vc-legend-main {{ display:none; }}
.vc-legend-side {{ flex-direction:column; gap:.4rem; font-size:.88rem;
  opacity:.9; margin:.3rem 0 0 0; }}

/* ---- measured cost of the options ------------------------------------ */
.vc-cost {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:.2rem 1.2rem;
  font-size:.88rem; padding:.55rem .85rem; margin:.5rem 0 .2rem 0;
  border:1px solid var(--vc-line); border-radius:.6rem; background:var(--vc-wash); }}
.vc-cost .vc-cost-h {{ font-size:.72rem; font-weight:700; letter-spacing:.07em;
  text-transform:uppercase; opacity:.62; }}
.vc-cost b {{ font-weight:700; }}

/* ---- recommendation card ------------------------------------------- */
.vc-head {{ display:flex; gap:.8rem; align-items:flex-start; }}
.vc-rank {{ flex:0 0 auto; width:1.9rem; height:1.9rem; border-radius:50%;
  background:var(--vc-accent); color:#fff; font-weight:800; font-size:.95rem;
  display:grid; place-items:center; margin-top:.05rem; }}
.vc-body {{ min-width:0; flex:1 1 auto; }}
.vc-name {{ font-size:1.18rem; font-weight:750; line-height:1.25;
  letter-spacing:-.01em; }}
.vc-meta {{ display:flex; flex-wrap:wrap; align-items:center; gap:.1rem .55rem;
  font-size:.84rem; opacity:.7; margin-top:.15rem; }}
.vc-meta > span + span::before {{ content:"\\00b7"; margin-right:.55rem; opacity:.7; }}
.vc-meta > .vc-clean::before {{ content:""; display:inline-block; width:.6em;
  height:.6em; margin-right:.38em; background:#0aac23; opacity:1;
  border-radius:0 100% 0 100%; transform:translateY(1px); }}
.vc-meta > .vc-reserved {{ color:var(--vc-accent); font-weight:650; opacity:1; }}
.vc-reason {{ margin:.55rem 0 .65rem 0; font-size:.97rem; line-height:1.5; }}

/* ---- score bar: one score split into its four components ------------ */
.vc-score {{ display:flex; flex-wrap:wrap; align-items:center; gap:.35rem 1rem; }}
.vc-bar {{ flex:1 1 8rem; display:flex; gap:2px; height:7px; border-radius:999px;
  overflow:hidden; }}
.vc-bar > span {{ display:block; height:100%; min-width:0; }}
.vc-figs {{ flex:0 0 auto; display:flex; gap:.9rem; font-size:.78rem; opacity:.85; }}
.vc-figs span {{ white-space:nowrap; }}
.vc-sw {{ display:inline-block; width:.65rem; height:.65rem; border-radius:2px;
  margin-right:.32rem; vertical-align:-1px; }}
.c-popularity {{ background:var(--vc-pop); }}
.c-content    {{ background:var(--vc-content); }}
.c-item_item  {{ background:var(--vc-item); }}
.c-als        {{ background:var(--vc-als); }}

/* ---- sidebar ---------------------------------------------------------- */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding-top:1.4rem; }}
.vc-side-h {{ font-size:.75rem; font-weight:700; letter-spacing:.08em;
  text-transform:uppercase; opacity:.62; margin:.6rem 0 .1rem 0; }}
.vc-mobile-hint {{ display:none; font-size:.82rem; opacity:.7; margin:.3rem 0 0 0; }}

/* ---- widgets and footer --------------------------------------------- */
[data-testid="stExpander"] summary {{ font-weight:600; }}
/* "Why this?" sits inside a bordered card already: no second box. */
[class*="st-key-card"] [data-testid="stExpander"] details {{ border:0;
  border-top:1px solid var(--vc-line); border-radius:0; }}
[class*="st-key-card"] [data-testid="stExpander"] summary {{ padding-left:0;
  padding-right:0; font-weight:500; font-size:.9rem; }}
.vc-note {{ font-size:.88rem; opacity:.8; margin:.1rem 0 .6rem 0; }}
.vc-foot {{ font-size:.8rem; opacity:.62; margin:1.1rem 0 .6rem 0; }}

/* ---- narrow screens ------------------------------------------------ */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding-left:1rem; padding-right:1rem; }}
  .vc-hero h1.vc-h1 {{ font-size:1.8rem; }}
  .vc-name {{ font-size:1.1rem; }}
}}

/* Streamlit folds the sidebar at 768px, not 640px: below that, the controls and
   the colour key are behind the arrow, so the key and a pointer show here. */
@media (max-width: 768px) {{
  .vc-mobile-hint {{ display:block; }}
  .vc-legend-main {{ display:flex; }}
}}
</style>
"""


# --------------------------------------------------------------------------
# HTML builders
# --------------------------------------------------------------------------

def hero_html() -> str:
    return """
<div class="vc-hero">
  <h1 class="vc-h1">Vehicle Advisor</h1>
  <p class="vc-lead">What similar households own next.</p>
</div>"""


def side_heading_html(text: str) -> str:
    return f'<div class="vc-side-h">{esc(text)}</div>'


def mobile_hint_html() -> str:
    """Shown only on a phone, where the sidebar is folded away behind an arrow."""
    return '<div class="vc-mobile-hint">Options: arrow at top left.</div>'


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def heading_html(n_shown: int, summary: dict, cold_detail: str | None) -> str:
    """'Top 10' and a one-line profile of the list; cold visitors see their answers."""
    bits = []
    if cold_detail:
        bits.append(esc(cold_detail))
    bits += [_plural(summary["body_types"], "body type"),
             _plural(summary["makes"], "make"),
             f'{summary["clean_fuel"]} hybrid/EV']
    line = " · ".join(bits)
    return f'<div class="vc-h2">Top {n_shown}</div><div class="vc-sub">{line}</div>'


def legend_html(where: str = "side") -> str:
    """
    One legend for the whole list; each card then needs only swatches and numbers.

    `where` is "side" for the sidebar's vertical key, or "main" for the row above
    the list, which the stylesheet shows on a phone only.
    """
    parts = [f'<span><i class="vc-sw c-{name}"></i>{esc(SHORT_NAMES[name])}</span>'
             for name in COMPONENTS]
    return f'<div class="vc-legend vc-legend-{where}">{"".join(parts)}</div>'


def _signed(value: float, digits: int = 1, unit: str = "") -> str:
    """'-1.5' -> '−1.5%': a real minus sign, and an explicit plus."""
    return f"{value:+.{digits}f}{unit}".replace("-", "−")


def cost_html(row, base) -> str:
    """
    What the chosen options cost, from a row of the measured table.

    `row` and `base` are rows of `week5_intervention_cost.csv`: the chosen
    setting and the model as evaluated. Nothing is computed beyond differences
    already in the table.
    """
    clean = "clean fuel share of slots"
    makes = "mean makes per slate"
    items = [
        ("NDCG@10", _signed(row["NDCG change"], 1, "%"),
         "Ranking accuracy on held-out test households"),
        ("Hit rate@10", _signed(row["hit rate change"], 1, "%"),
         "Share of test households with an owned vehicle in their top 10"),
        ("Hybrid/EV slots",
         f"{100 * base[clean]:.1f}% → {100 * row[clean]:.1f}%",
         "Share of all recommendation slots going to hybrids and EVs"),
        ("Makes per list",
         f"{base[makes]:.1f} → {row[makes]:.1f}",
         "Average number of manufacturers in a list"),
    ]
    cells = "".join(f'<span title="{esc(tip)}">{esc(label)} <b>{esc(val)}</b></span>'
                    for label, val, tip in items)
    return (f'<div class="vc-cost"><span class="vc-cost-h" title="Measured offline in '
            f'notebook 07 on 20,000 test households, against the default list">'
            f'Measured cost</span>{cells}</div>')


def foot_html(repo_url: str) -> str:
    return (f'<div class="vc-foot">Ownership is not preference: this shows what similar US '
            f'households own (2017), not what to buy. Prices are not offers. &nbsp;·&nbsp; '
            f'<a href="{esc(repo_url)}" target="_blank" rel="noopener">Source</a></div>')


def pretty_vehicle(item_id: str) -> str:
    """'Toyota Camry [Gas]' -> 'Toyota Camry (Gas)' for sentences."""
    if item_id.endswith("]") and " [" in item_id:
        name, fuel = item_id[:-1].rsplit(" [", 1)
        return f"{name} ({fuel})"
    return item_id


def short_reason(text: str) -> str:
    """
    A headline sentence trimmed for the card.

    Drops the '(57% of the evidence)' and ', 27% of the match' asides, the
    default ' [Gas]' tag, and the raw segment key a cold-start sentence carries,
    '(07 | Urban)' (the visitor's own answers are in the heading). The untrimmed
    sentence is under "Why this?". If the model's wording ever changes, nothing
    matches and the sentence is shown as it came.
    """
    text = re.sub(r"\s*\(\d+% of the evidence\)", "", text or "")
    text = re.sub(r",\s*\d+% of the match\)", ")", text)
    text = re.sub(r"\s*\(\d+ \| (?:Urban|Rural)\)", "", text)
    text = text.replace(" [Gas]", "")
    return text.strip()


def plain_segment(text: str, income_labels: dict) -> str:
    """
    '(07 | Urban)' -> '($75,000 to $99,999, urban)' in the full evidence text.

    The cold-start sentence carries the model's internal segment key, an NHTS
    income code and an area. A visitor should read their own answers back, not a
    code. Done here, in the presentation layer, so the model's wording (which the
    API also returns) is untouched. An unknown code is left as it came.
    """
    def swap(m):
        label = income_labels.get(m.group(1))
        return f"({label}, {m.group(2).lower()})" if label else m.group(0)
    return re.sub(r"\((\d{2}) \| (Urban|Rural)\)", swap, text or "")


def _sentence(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def card_html(row, attribution: pd.DataFrame) -> str:
    """
    The visible part of one recommendation card.

    `row` is one line of `VehicleAdvisor.recommend`; `attribution` is that
    item's four-way decomposition from `VehicleAdvisor.attribution`.
    """
    clean = row.fuel == "Hybrid/Electric"
    meta = [f"<span>{esc(row.body)}</span>",
            f'<span class="vc-clean">{esc(row.fuel)}</span>' if clean
            else f"<span>{esc(row.fuel)}</span>"]
    if pd.notna(row.price_usd):
        meta.append(f'<span title="Typical listing price">${row.price_usd / 1000:.1f}k</span>')
    if pd.notna(row.mpg_combined):
        meta.append(f"<span>{row.mpg_combined:.0f} mpg</span>")
    if row.reserved_slot:
        meta.append('<span class="vc-reserved" title="Held for a hybrid or electric '
                    'vehicle by the Options setting">Reserved slot</span>')

    share = dict(zip(attribution["component"], attribution["share"]))
    segments, figures, spoken = [], [], []
    for name in COMPONENTS:
        s = float(share.get(name, 0.0))
        pct = 100 * s
        label = SHORT_NAMES[name]
        spoken.append(f"{label} {pct:.0f}%")
        if s > 0:
            segments.append(f'<span class="c-{name}" style="width:{pct:.2f}%" '
                            f'title="{esc(label)}: {pct:.0f}% of the score"></span>')
        figures.append(f'<span title="{esc(label)}"><i class="vc-sw c-{name}"></i>'
                       f'{pct:.0f}%</span>')

    return f"""
<div class="vc-head">
  <div class="vc-rank" aria-label="Rank {row.rank}">{row.rank}</div>
  <div class="vc-body">
    <div class="vc-name" role="heading" aria-level="3">{esc(row.vehicle)}</div>
    <div class="vc-meta">{"".join(meta)}</div>
    <p class="vc-reason">{esc(_sentence(short_reason(row.reason)))}</p>
    <div class="vc-score">
      <div class="vc-bar" role="img" aria-label="What this score is made of: {esc(', '.join(spoken))}">{"".join(segments)}</div>
      <div class="vc-figs">{"".join(figures)}</div>
    </div>
  </div>
</div>
"""
