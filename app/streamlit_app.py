"""Streamlit demo: which wholesale customers to contact this quarter, why, and what to say.

Reads the batch scores written by ``uv run python -m churn.score`` (decision D-025).

Usage:
    uv run streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# The online demo installs only app/requirements.txt: import the package from src/ directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from churn.serving import ACTION_ORDER, CALLS, load_scores  # noqa: E402

ACTION_LABELS = {
    "service_recovery_call": "Service recovery call",
    "reactivation_call": "Reactivation call",
    "second_order_call": "Second-order call",
    "reorder_reminder_email": "Restocking email",
    "no_action": "No contact",
}
SOURCE_LABELS = {
    "llm": "Written by Claude, accepted by the guardrails",
    "llm_retry": "Written by Claude, accepted after one correction",
    "template": "Template: no Claude answer cached for this customer",
    "rule": "Rule: low risk, no contact and no LLM call",
}
RED, BLUE = "#e34948", "#2a78d6"  # raises / lowers the risk


def money(value: float) -> str:
    return f"£{value:,.0f}"


st.set_page_config(page_title="Churn retention", page_icon="📦", layout="wide")
scores = load_scores()
summary = scores.summary()
season = summary["season"]

st.title("Which wholesale customers to contact this quarter")
st.caption(
    f"UK online wholesaler of gifts and homeware, active customers at the scoring cutoff "
    f"({summary['cutoff_date']}). Churn = no purchase in the next 90 days. "
    "Model: LightGBM, calibrated; actions: expected-gain rule; briefs: Claude with guardrails."
)

calls = sum(summary["actions"][a] for a in CALLS)
cols = st.columns(4)
cols[0].metric("Active customers", f"{summary['customers']:,}")
cols[1].metric("Calls worth their cost", f"{calls:,}")
cols[2].metric("Restocking emails", f"{summary['actions']['reorder_reminder_email']:,}")
cols[3].metric("Mean churn probability", f"{summary['mean_churn_probability']:.0%}")
st.info(
    f"December effect: the model saw one December cutoff in training "
    f"({', '.join(season['training_cutoffs_same_month'])}), when "
    f"{season['observed_churn_same_month']:.0%} of active customers bought nothing in the "
    "next 90 days. It applies that level to this cutoff, hence the high probabilities and "
    "the many calls: the ranking of customers matters more than the level."
)

with st.sidebar:
    st.header("Filters")
    chosen = st.multiselect(
        "Action",
        ACTION_ORDER,
        default=list(CALLS),
        format_func=ACTION_LABELS.get,
    )
    segments = st.multiselect(
        "Segment", ["regular customer", "new customer"], ["regular customer", "new customer"]
    )
    only_llm = st.toggle("Only briefs written by Claude", value=False)

rows = [
    c
    for c in scores.customers
    if c["recommendation"]["action"] in chosen
    and c["segment"] in segments
    and (not only_llm or c["recommendation"]["source"] in ("llm", "llm_retry"))
]
table = pd.DataFrame(
    {
        "customer": [c["customer_id"] for c in rows],
        "action": [ACTION_LABELS[c["recommendation"]["action"]] for c in rows],
        "churn probability": [c["churn_probability"] for c in rows],
        "net revenue, last 90 days": [c["net_sales_90d"] for c in rows],
        "expected gain of a call": [c["call_gain"] for c in rows],
        "segment": [c["segment"] for c in rows],
        "country": [c["country"] for c in rows],
        "brief": [c["recommendation"]["source"] for c in rows],
    }
)

st.subheader(f"Priority list ({len(rows):,} customers, highest expected gain of a call first)")
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=320,
    column_config={
        "customer": st.column_config.NumberColumn(format="%d"),
        "churn probability": st.column_config.ProgressColumn(
            format="percent", min_value=0, max_value=1
        ),
        "net revenue, last 90 days": st.column_config.NumberColumn(format="£%.0f"),
        "expected gain of a call": st.column_config.NumberColumn(format="£%.2f"),
    },
)

if not rows:
    st.stop()

customer_id = st.selectbox("Customer", [c["customer_id"] for c in rows])
c = scores.get(customer_id)
rec = c["recommendation"]

st.subheader(f"Customer {customer_id}: {ACTION_LABELS[rec['action']]}")
left, right = st.columns([2, 3])
with left:
    st.metric("Churn probability, next 90 days", f"{c['churn_probability']:.0%}")
    st.metric("Net revenue, last 90 days", money(c["net_sales_90d"]))
    st.metric("Expected net gain of a call", f"£{c['call_gain']:,.2f}")
    st.caption(f"{c['segment'].capitalize()}, {c['country']}.")
with right:
    factors = [{**f, "effect": "raises risk"} for f in c["factors_raising_risk"]] + [
        {**f, "effect": "lowers risk"} for f in c["factors_lowering_risk"]
    ]
    if factors:
        chart_data = pd.DataFrame(factors).assign(
            label=lambda d: d["description"] + " = " + d["value"]
        )
        chart = (
            alt.Chart(chart_data)
            .mark_bar()
            .encode(
                x=alt.X("contribution:Q", title="SHAP contribution (log-odds)"),
                y=alt.Y("label:N", sort="-x", title=None),
                color=alt.Color(
                    "effect:N",
                    scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[RED, BLUE]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["description", "value", "effect"],
            )
            .properties(height=240, title="Why the model sees this risk (season effect apart)")
        )
        st.altair_chart(chart, width="stretch")

st.markdown(f"**{rec['headline']}**")
for reason in rec["reasons"]:
    st.markdown(f"- `{reason['factor']}` ({reason['effect']}): {reason['explanation']}")
if rec["talking_points"]:
    st.markdown("**Talking points**")
    for point in rec["talking_points"]:
        st.markdown(f"- {point}")
st.caption(SOURCE_LABELS[rec["source"]] + (f" ({rec['note']})" if rec["note"] else ""))

st.divider()
st.caption(
    "Data: Online Retail II, Daqing Chen, UCI Machine Learning Repository, CC BY 4.0. "
    "Customer IDs are the anonymous numbers of the public dataset. Expected gain: 20% of "
    "churners kept by a call, £20 per call, 30% margin (business hypotheses, not measured)."
)
