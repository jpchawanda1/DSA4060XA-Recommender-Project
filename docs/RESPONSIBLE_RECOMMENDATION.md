# Responsible recommendation

Week 5 of the DSA 4060XA individual project. Six issues, in the order of how
much evidence there is for them rather than how comfortable they are to
discuss. Everything with a number attached was measured in
[`notebooks/07_prototype_and_responsibility.ipynb`](../notebooks/07_prototype_and_responsibility.ipynb)
on the chosen final model — the weighted hybrid — and written to
`data/cleaned/week5_*.csv`. Nothing here is a plausible-sounding risk invented
to fill a section.

One framing point first, because it governs everything below. **None of these
models is given household income as an input.** Content-based filtering uses
vehicle attributes, item-item CF uses co-ownership, ALS uses latent factors
over the ownership matrix, popularity uses counts. Income enters only through
what households at each income level already own, which the models then learn
and faithfully repeat. Every disparity below is therefore inherited, not
coded — which makes it harder to notice and no less real.

---

## 1. Harmful recommendation: the system almost never offers a cleaner vehicle

**The finding.** Hybrid and electric vehicles are **149 of the 780 items in
the catalogue — 19.1%**. They receive **0.35% of all recommendation slots.**

That is not a rounding artefact of a sparse category; it is a more than fiftyfold
suppression, relative to the catalogue, of a category that exists in the data. The mechanism is ordinary
and that is the point: hybrids were rare in the 2017 US fleet, so they sit in
the long tail of the popularity distribution, they are co-owned with few
things, and the latent factors have little signal to learn from. Every
component of the blend independently has a reason to leave them out, and the
blend adds those reasons together.

**Why it is a harm and not just a metric.** A vehicle recommendation is not a
film suggestion. It nudges a decision with a decade-long emissions
consequence, and it does so at the exact moment a household is open to
changing category. A system that shows a combustion vehicle in 99.65% of slots
is not neutral about that decision; it is quietly recommending the status quo
to everyone, and calling it personalisation.

**The income gradient makes it worse.** The share of clean-fuel slots trends
upward across the income brackets: the top bracket's slates are **2.0 times** as
likely to contain a hybrid or EV as the bottom bracket's (0.55% against
0.28%). The households that would benefit most from lower running costs are
shown the option least often. See
[`images/07_clean_fuel_by_income.png`](../images/07_clean_fuel_by_income.png).

**What was done about it.** A **clean-fuel slate quota**: reserve up to *k* of
the *N* slots for the best-scoring hybrid or electric candidates, giving up the
slate's *lowest*-scoring conventional vehicles. It is implemented once, in
`src/serving.py`, and the same function serves the prototype and prices the
cost offline, so the cost quoted below is a measurement of the code that
actually runs.

| Setting | Clean-fuel share of slots | NDCG@10 | Cost |
| --- | --- | --- | --- |
| As evaluated | 0.35% | 0.1370 | — |
| **1 slot of 10** | **10.0%** | 0.1350 | **−1.5%** |
| 2 slots of 10 | 20.0% | 0.1301 | −5.1% |
| 3 slots of 10 | 30.0% | 0.1236 | −9.8% |

**The curve bends: the second slot costs about 2.4 times as much as the first**
for the same gain in exposure. One reserved slot is the setting this project
recommends: nearly thirty times the exposure for one and a half percent of a
ranking metric. Two slots are defensible if twice that exposure is judged worth
about 3.4 times the accuracy cost — but that is a policy judgement, and it belongs
to whoever operates the system, not to the person who tuned it. The prototype
exposes the control, leaves it **off** until a user turns it on, and shows the
measured costs once it is used.

Two properties of the quota are worth stating because they are what make it
defensible rather than cosmetic:

- **It costs the weakest recommendations, not the best ones.** The displaced
  items are the bottom of the slate, and which items were displaced is
  returned by the function for audit.
- **It applies to every household.** A fairness intervention that only fires
  where the model already had a hybrid candidate would widen the income
  gradient rather than close it. Reserving slots unconditionally flattens the
  gradient: with two reserved slots every bracket sits at 20%.

**What it does not fix.** The quota changes the output, not the belief. The
model still thinks hybrids are unlikely for most households, and it is right
about the 2017 data. Fixing the belief needs different training data, not a
re-rank, and this report does not pretend otherwise.

---

## 2. Popularity bias and the filter bubble

**The finding.** The popularity baseline shows **1.8% of the catalogue** at
K=10. The chosen model shows **34%** — a nineteenfold improvement that was
bought on purpose, not received by luck: the selection rule used throughout
weeks 3 and 4 is *"among settings within 2% of the best validation NDCG@10,
take the highest catalogue coverage"*, which exists precisely so that the
system could not be optimised into a list of the ten most common cars in
America.

Residual bias is still large and is reported rather than buried: **96% of
recommendation slots come from the 50 most-owned vehicles** — that is, 780
items are available and the output is drawn overwhelmingly from the first 50.
A household that owns a
Camry is shown a Corolla, a RAV4 and an F-150 — all true, all popular, and
collectively a narrow view of 780 options.

**The intervention, and why it was rejected as a default.** A maximal-marginal-relevance
diversity re-rank over the content features was implemented and priced.
At lambda 0.2 it costs **1.8% of NDCG@10** and *reduces* catalogue coverage
from 0.276 to **0.249**. (Coverage depends on how many households are being
served, so these two figures come from the 20,000-household sample used for
the whole intervention sweep, where the unmodified model measures 0.276 rather
than the 0.34 it reaches across all 72,725 test households. The comparison is
within one sample throughout.) That result is worth dwelling on: **varying each list
is not the same as widening the catalogue.** MMR makes an individual slate
look more varied while pushing every household towards the same spread of
"different" alternatives, so the union across households gets smaller. At
lambda 0.4 it costs 10.7% of NDCG@10 and does raise coverage to 0.32, but by
then the slate is barely a recommendation.

It ships implemented, priced and off. The honest summary is that the filter
bubble here is mostly a *data* property — ownership really is concentrated —
and that generic diversification did not widen the catalogue at a tolerable cost.
The targeted quota in section 1 widens exposure to cleaner vehicles specifically.

---

## 3. Privacy: the system asks for as little as it can, and this was tested

**The design.** A household that names one vehicle is asked for nothing else —
no income, no location, no identity, no account. Income bracket and
urban/rural are requested in exactly one situation: when the household owns
nothing at all, so there is no profile to build. The prototype says so on
screen at the moment it asks, rather than collecting the fields by default and
justifying it later.

**The test.** Data minimisation is usually asserted. Here it was measured, by
evaluating three cold-start models that differ only in what they are allowed
to know:

| Cold-start model | Segments | NDCG@10 | Gain |
| --- | --- | --- | --- |
| Income × urban/rural | 26 | 0.0557 | +2.3% over geography alone |
| Urban/rural only | 2 | 0.0544 | +21% over nothing |
| No household attributes | 0 | 0.0449 | — |

**Knowing a household's income is worth 2.3% of NDCG@10 over knowing only
whether it is urban or rural.** Geography alone — a single bit, and a far less
sensitive one — captures most of what the income question buys. And both are
dwarfed by the value of a single owned vehicle: the warm model scores about
2.5 times the best cold-start figure.

**The list the prototype actually serves was measured too, and it loses to
asking nothing.** Its cold-start path is the weighted blend with item-item CF and
ALS silent, which leaves popularity mixed with the segment centroid. On the same
20,000 households:

| Cold-start list | Asks for | HitRate@10 | NDCG@10 | Coverage@10 |
| --- | --- | --- | --- | --- |
| Prototype: popularity + segment centroid | income, area | 0.2034 | 0.1079 | 3.6% |
| Plain popularity | nothing | **0.2318** | **0.1217** | 1.7% |

The income and area questions buy a list that varies a little by segment, at the
price of accuracy. On this evidence they have not earned their place: the better
design is to serve popularity to a household with no history and ask for neither.
**The prototype has not yet been changed to do this.** Either way, one owned
vehicle is worth more than both questions: **ask for a car, not a salary.**

Two further properties are inherited from the data and worth recording:

- **The source data is already disclosure-controlled.** NHTS suppresses the
  `MODEL` field as `XXXXX` wherever make and model together could
  re-identify a household. Those records are treated as missing, never
  reconstructed from other columns.
- **The prototype persists nothing.** A session's basket is scored and
  discarded; there is no profile store, so there is no profile store to leak.

---

## 4. Cold start, and the fairness trap inside it

Cold start is **weak, and it is not neutral**, and the two halves of that
sentence matter equally.

Weak: the prototype's cold-start list reaches about **80% of the warm model's
HitRate@10** (0.2034 against 0.2552) and falls below plain popularity (0.2318).
The segment centroid on its own reaches only 41% of the warm model's NDCG@10.

Not neutral: **it works precisely because income and geography predict
ownership**, which is the same mechanism that produces the clean-fuel gradient
in section 1. A low-income rural household that owns nothing is shown the
most-owned pickups in the country, because that is what its segment owns. The
cold-start path is the moment where the system is most likely to tell someone
what people like them are supposed to drive.

Three responses, all of them partial:

1. The interface **labels the cold-start path as the weaker option it is**
   rather than presenting the list as equivalent to a warm recommendation.
2. The clean-fuel quota, when switched on, applies to cold-start slates too, so
   the case with the strongest segment effect need not get the narrowest fuel mix.
3. The interface's first action is to ask for a vehicle, because one vehicle
   moves the household off this path entirely.

A segment centroid is the honest cold-start model — it is measured against the
warm models in notebook 06 rather than assumed adequate — but "honest" here
means its weakness is documented, not that it is fair.

---

## 5. Explainability

A real loss of the chosen model against plain item-item CF was
explainability: a blend can say which *component* liked an item, which is not
a reason a person can check. Week 5 closed that gap **without changing the
model**, and the distinction matters — nothing in notebook 06's results moved.

The blend is a weighted sum of per-household normalised scores, so a score
decomposes **exactly** into component shares. No surrogate model, no
approximation. Each component is then asked for its own evidence, from its own
fitted arrays:

- **item-item**: names the owned vehicles whose similarity rows pushed the
  item up, with each one's share of the evidence;
- **content**: names the feature blocks that matched and the item's level in
  each — "body type (SUV), price tier (upper-mid)";
- **ALS**: uses the exact linear decomposition of its own prediction
  (`y_i · A_u⁻¹ y_j` is owned vehicle *j*'s contribution to candidate *i*);
- **popularity**: states the household count and the item's rank.

Two deliberate choices in how this is presented, both stated in the code:

- **The headline sentence goes to the component with the most concrete
  evidence, not the largest share.** ALS carries weight 2.0 of 3.5 and is
  usually the largest single contributor, but "the latent factors liked it" is
  not checkable by a human, so the co-ownership sentence leads instead. This
  is a presentation choice, so the exact decomposition — including which
  component actually contributed most — is shown beside the sentence, and
  returned as separate fields (`reason_from`, `largest_contribution`) so the
  two can never be confused downstream.
- **User-facing numbers are shares, never raw model quantities.** An undamped
  cosine sum of 273.211 next to a car's name is worse than no number at all.

---

## 6. Manipulation, and what the system does not claim

**Manipulation.** The ranking is driven by co-ownership counts across 120,829
surveyed households and by a fixed item feature table. There is no
user-submitted content, no review score and no paid placement in the ranking,
so there is no cheap surface for a manufacturer or seller to game. The
realistic attack is upstream — influencing what the catalogue says a vehicle's
price tier or fuel economy is — which is why item features come from a public
listings dataset with a recorded match level per item (`price_source`,
`match_level`) rather than from anything a vendor supplies.

**What the system does not claim**, stated in the interface rather than only
in a report:

- **Ownership is not preference.** Every recommendation means "households like
  yours own this", which also reflects what they could afford, what was on the
  lot, and what they inherited.
- **The data is US and 2017.** The US fleet skews far more to pickups and
  large SUVs than most markets.
- **No price shown is an offer**, and nothing here is advice to buy.

---

## Summary table

| Issue | Measured? | Status |
| --- | --- | --- |
| Harmful recommendation (clean fuel) | Yes — 0.35% of slots vs 19% of catalogue | 1-slot quota recommended, cost −1.5% NDCG@10; off by default in the prototype |
| Fairness across income | Yes — 2.0× gradient top vs bottom bracket | A quota gives every bracket the same share (20% with two slots) |
| Popularity bias / filter bubble | Yes — 96% of slots from the top 50 items | Coverage 1.8% → 34% by selection rule; diversity re-rank priced and rejected as default |
| Privacy | Yes — income worth +2.3% NDCG@10 over geography alone; both questions lose to popularity | Asked only in the cold-start case, nothing persisted; recommended to drop them |
| Cold start | Yes — below popularity alone (0.203 vs 0.232 HitRate@10) | **Open**: labelled as weaker; serving popularity is the recommended fix |
| Explainability | n/a — exact decomposition | Closed in week 5 without changing the model |
| Manipulation | No — argued from the data flow | No user content or paid placement in the ranking |
