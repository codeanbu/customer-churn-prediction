import io
import json
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.client import score, score_csv
from src.schemas import Customer

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
FIELDS = Customer.model_json_schema()["properties"]
RISK_LEVELS = ["High", "Medium", "Low"]
COLORS = {"High": "#BC4042", "Medium": "#B46B04", "Low": "#08796D"}
ACTIONS = {
    "Low": "Continue routine follow-up.",
    "Medium": "Review the account and check for billing or service concerns.",
    "High": "Prioritize a retention call and ask about recent service issues.",
}
GROUPS = {
    "Account and billing": [
        ("tenure", "Tenure (months)"), ("Contract", "Contract"),
        ("PaymentMethod", "Payment method"), ("PaperlessBilling", "Paperless billing"),
        ("MonthlyCharges", "Monthly charges"), ("TotalCharges", "Total charges"),
    ],
    "Services": [
        ("PhoneService", "Phone service"), ("MultipleLines", "Multiple lines"),
        ("InternetService", "Internet service"), ("OnlineSecurity", "Online security"),
        ("OnlineBackup", "Online backup"), ("DeviceProtection", "Device protection"),
        ("TechSupport", "Tech support"), ("StreamingTV", "Streaming TV"),
        ("StreamingMovies", "Streaming movies"),
    ],
    "Customer profile": [
        ("gender", "Gender"), ("SeniorCitizen", "Senior citizen"),
        ("Partner", "Partner"), ("Dependents", "Dependents"),
    ],
}

st.set_page_config(page_title="Churn | Retention Workspace", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1240px; padding-top: 4rem;}
    .churn-hero {
        background: radial-gradient(ellipse at top right, #15675e 0%, #12364a 44%, #0c2439 82%);
        color: #fff; border-radius: 18px; padding: clamp(20px, 3vw, 32px);
        border: 1px solid #386675;
    }
    .churn-hero p {color: #cce5e4; margin: .5rem 0 0; font-size: 1rem;}
    .churn-hero h1 {color: #fff; padding: 0; font-size: clamp(2rem, 4vw, 2.65rem);}
    .churn-hero small {display:block; letter-spacing:.15em; color:#9DE5DB; font-weight:700; margin-bottom:.5rem;}
    [data-testid="stForm"], [data-testid="stMetric"] {background:#fff;}
    .helper {color:#40586A; font-size:.9rem; line-height:1.5;}
    .churn-hero {margin-bottom:.5rem;}
    .assessment {background:#fff; border:1px solid #d4e1e7; border-radius:16px; padding:20px;}
    .scoreline {display:flex; align-items:center; gap:22px; flex-wrap:wrap;}
    .score-ring {width:142px; height:142px; border-radius:50%; display:grid; place-items:center;
        background:conic-gradient(var(--band) var(--score), #e7eef1 0);}
    .score-ring div {background:white; border-radius:50%; width:120px; height:120px;
        display:flex; flex-direction:column; justify-content:center; align-items:center;}
    .score-ring b {font-size:1.75rem; letter-spacing:-.05em;}
    .scoreline small {color:#425D70; font-size:.84rem;}
    .decision {display:grid; gap:2px;}
    .decision strong {font-size:1.35rem;}
    .assessment p {border-top:1px solid #E2E9EE; margin:16px 0 0; padding-top:14px;}
    .band-row {display:grid;grid-template-columns: 75px 1fr 99px;align-items:center;gap:10px;margin:14px 0;}
    .track {background:#DFE9EF;border-radius:6px;overflow:hidden;}
    .track div {height:12px;}
    .band-row span:last-child {text-align:right;font-variant-numeric:tabular-nums;}
    div[data-testid="stMetric"] {
        border: 1px solid #6b8c943d; border-left: 3px solid #269d85;
        border-radius: 12px; padding: .85rem 1rem;
    }
    @media (max-width: 650px) {
        .block-container {padding: 3.75rem 1rem 2rem;}
        .churn-hero {padding: 18px; margin-bottom: .4rem;}
        .churn-hero h1 {font-size: 1.65rem;}
        .scoreline {gap:12px;justify-content:space-evenly;}
        .assessment {padding:14px;}
        .band-row {font-size:.86rem;grid-template-columns: 55px 1fr 90px;}
        [data-testid="stTabs"] [role="tab"] p {font-size: .8rem;}
        [data-testid="stTabs"] [role="tablist"] {gap: .7rem;}
    }
    </style>
    <section class="churn-hero">
      <small>TELECOM &nbsp; / &nbsp; CHURN PREDICTION</small>
      <h1>Retention Workspace</h1>
      <p>Assess an account, plan outreach and explore what the model relies on.</p>
    </section>
    """,
    unsafe_allow_html=True,
)


def note(text):
    st.html(f'<div class="helper">{escape(text)}</div>')


def load_sample(row):
    for name in FIELDS:
        value = row.get(name)
        if pd.notna(value):
            st.session_state[f"customer_{name}"] = value
    st.session_state["customer_missing_total"] = pd.isna(row.get("TotalCharges"))
    st.session_state.pop("single_result", None)


def input_field(name, label):
    key = f"customer_{name}"
    options = FIELDS[name].get("enum")
    if options is not None:
        if name == "SeniorCitizen":
            return st.selectbox(label, options, key=key, format_func=lambda value: "Yes" if value else "No")
        return st.selectbox(label, options, key=key)
    if name == "tenure":
        return st.number_input(label, min_value=0, step=1, key=key)
    return st.number_input(label, min_value=0.0, step=0.01, key=key)


def assessment(result, cutoff):
    probability = float(result["churn_probability"])
    risk = result["risk_level"]
    prediction = "Yes" if result["prediction"] == "Yes" else "No"
    distance = abs(probability - cutoff) * 100
    direction = "above" if probability >= cutoff else "below"
    gap = f"{distance:.2f} percentage points {direction} the Yes cutoff"
    if distance < 0.005:
        gap = "Within 0.005 percentage points of the Yes cutoff"
    st.html(f"""
        <section class="assessment">
          <div class="scoreline">
            <div class="score-ring" style="--band:{COLORS[risk]};--score:{probability:.4%}">
              <div><b>{probability:.2%}</b><small>Churn estimate</small></div>
            </div>
            <div class="decision">
              <small>Predicted churn</small><strong>{prediction}</strong>
              <small>Risk band</small><strong style="color:{COLORS[risk]}">{risk}</strong>
            </div>
          </div>
          <p>{gap} of {cutoff:.2%}.</p>
          <p><b>Suggested follow-up</b><br>{ACTIONS[risk]}</p>
        </section>
    """)


def risk_strip(score, settings):
    medium = settings["medium_cutoff"]
    high = settings["high_cutoff"]

    bands = pd.DataFrame({
        "risk": ["Low", "Medium", "High"],
        "start": [0.0, medium, high],
        "end": [medium, high, 1.0],
    })
    scale = alt.Scale(domain=[0, 1])
    color = alt.Color("risk:N", scale=alt.Scale(domain=RISK_LEVELS, range=[COLORS[level] for level in RISK_LEVELS]), legend=None)
    bar = alt.Chart(bands).mark_bar(size=18, cornerRadius=2).encode(
        x=alt.X("start:Q", scale=scale, axis=alt.Axis(title=None, format=".2%", values=[0, medium, high, 1])),
        x2="end:Q", color=color,
        tooltip=["risk:N", alt.Tooltip("start:Q", format=".2%"), alt.Tooltip("end:Q", format=".2%")],
    )
    marker = alt.Chart(pd.DataFrame({"score": [score]})).mark_tick(
        color="#172b40", size=32, thickness=4
    ).encode(x=alt.X("score:Q", scale=scale))
    strip = bar if score is None else bar + marker
    st.altair_chart(strip.properties(height=42), width="stretch")
    st.markdown(f"**Low** below {medium:.2%} · **Medium** from {medium:.2%} · **High** from {high:.2%}")
    st.write("Medium and High both predict **Yes**. The High band helps the team decide whom to call first.")
    marker_text = "The marker shows the last submitted score. " if score is not None else ""
    note(marker_text + "Cutoffs are rounded. Scores have not been calibrated.")


def portfolio_summary(scored):
    count = len(scored)
    flagged = int(scored["prediction"].eq("Yes").sum())
    counts = scored["risk_level"].value_counts()
    total, flagged_col, high, mean = st.columns(4)
    total.metric("Accounts", f"{count:,}")
    flagged_col.metric("Predicted Yes", f"{flagged:,}", help=f"{flagged/count:.1%} of all accounts")
    high.metric("High priority", f"{counts.get('High', 0):,}")
    mean.metric("Mean score", f"{scored['churn_probability'].mean():.2%}",
                help="Average model score across the full upload. Actual churn is unknown.")
    st.markdown("#### Risk distribution")
    for band in RISK_LEVELS:
        n = counts.get(band, 0)
        share = n / count
        st.html(f"""
            <div class="band-row"><b>{band}</b>
              <div class="track"><div style="width:{share:.4%};background:{COLORS[band]}"></div></div>
              <span>{n:,} · {share:.1%}</span>
            </div>
        """)
    note("These totals cover the full file. Filters below affect only the table.")


def show_customer(sample_path, settings):
    form_panel, result_panel = st.columns([1.25, 1], gap="large")
    with form_panel:
        st.subheader("Customer details")
        if sample_path.is_file():
            sample = pd.read_csv(sample_path, dtype={"customerID": str})
            example_buttons = st.columns(2)
            for index, row in enumerate(sample.head(2).to_dict(orient="records")):
                example_buttons[index].button(
                    f"Load {row['customerID']}", key=f"example_{index}",
                    on_click=load_sample, args=(row,)
                )

        with st.form("customer_form"):
            customer = {}
            for index, (group, entries) in enumerate(GROUPS.items()):
                with st.expander(group, expanded=index == 0):
                    columns = st.columns(2)
                    for position, (name, label) in enumerate(entries):
                        with columns[position % 2]:
                            customer[name] = input_field(name, label)
                    if index == 0:
                        missing_total = st.checkbox(
                            "Total charges are unavailable", key="customer_missing_total"
                        )
            submitted = st.form_submit_button("Assess churn risk", type="primary")
        if submitted:
            if missing_total:
                customer["TotalCharges"] = None
            with st.spinner("Scoring customer…"):
                try:
                    st.session_state["single_result"] = score("/predict", customer)
                except ValueError as error:
                    st.session_state.pop("single_result", None)
                    st.error(str(error))

    with result_panel:
        st.subheader("Risk assessment")
        result = st.session_state.get("single_result")
        if result is None:
            st.info("Enter customer details or load an example, then select Assess churn risk.")
        else:
            assessment(result, settings["decision_threshold"])

        st.markdown("#### How to read the score")
        risk_strip(result["churn_probability"] if result else None, settings)


def clear_portfolio():
    st.session_state.pop("batch_result", None)


def show_portfolio(sample_path):
    st.subheader("Score a customer portfolio")
    note("Upload a CSV with the customer fields. Customer IDs and row order are preserved in the full export.")
    if sample_path.is_file():
        st.download_button("Download example CSV", sample_path.read_bytes(), "sample.csv", "text/csv")
    upload = st.file_uploader("Customer CSV", type="csv", on_change=clear_portfolio)

    if upload is not None and st.button("Score portfolio", type="primary"):
        st.session_state.pop("batch_result", None)
        try:
            with st.spinner("Validating rows and scoring the portfolio…"):
                scored = score_csv(io.BytesIO(upload.getvalue()))
            st.session_state["batch_result"] = scored
        except ValueError as error:
            st.error(str(error))

    if upload is None:
        st.info("Try the two-row example CSV to preview the outreach list.")
    else:
        note("Use 0 or 1 for SeniorCitizen. TotalCharges may be blank.")
    scored = st.session_state.get("batch_result")
    if scored is not None:
        show_outreach_list(scored)


def show_outreach_list(scored):
    # Filter the display only. The download always uses the original scored rows.
    portfolio_summary(scored)
    st.markdown("#### Outreach list")
    selected = st.multiselect("Show risk bands", RISK_LEVELS, default=RISK_LEVELS)
    prioritize = st.toggle("Sort highest score first", value=True)
    visible = scored[scored["risk_level"].isin(selected)]
    if prioritize:
        visible = visible.sort_values("churn_probability", ascending=False, kind="stable")
    note(f"Showing {len(visible):,} of {len(scored):,} customers.")
    if visible.empty:
        st.info("No customers match these bands. Choose another band to expand the list.")
    first = [name for name in ("customerID", "churn_probability", "risk_level", "prediction") if name in scored]
    st.dataframe(
        visible[first + [name for name in visible if name not in first]], hide_index=True, width="stretch",
        column_config={
            "customerID": "Customer ID",
            "risk_level": "Risk band",
            "prediction": "Predicted churn",
            "churn_probability": st.column_config.ProgressColumn(
                "Churn estimate", min_value=0, max_value=1, format="percent"
            ),
        },
    )
    st.download_button(
        "Download all scored customers", scored.to_csv(index=False),
        "scored_customers.csv", "text/csv", on_click="ignore"
    )


def show_drivers():
    st.subheader("What influences the model?")
    importance_path = ARTIFACTS / "feature_importance.csv"
    if importance_path.is_file():
        drivers = pd.read_csv(importance_path).sort_values("importance", ascending=False).head(10)
        labels = {name: label for group in GROUPS.values() for name, label in group}
        drivers["feature"] = drivers["feature"].replace(labels)
        st.write("We shuffled each input five times on the validation set. Longer bars show where the model lost more average precision. Hover over a bar for the exact drop.")
        amount = st.select_slider("Drivers to show", options=list(range(1, len(drivers) + 1)), value=len(drivers))
        top = drivers.head(amount)
        base = alt.Chart(top).encode(
            x=alt.X("importance:Q", title="Mean drop in average precision",
                    scale=alt.Scale(domain=[0, drivers["importance"].max() * 1.45])),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=115)),
            tooltip=[alt.Tooltip("feature:N", title="Input"),
                     alt.Tooltip("importance:Q", title="AP drop", format=".4f")],
        )
        bars = base.mark_bar(cornerRadiusEnd=4, color="#09796E", size=19)
        values = base.mark_text(align="left", dx=6, color="#14344B").encode(
            text=alt.Text("importance:Q", format=".4f")
        )
        st.altair_chart((bars + values).properties(height=max(120, amount * 37)), width="stretch")
        lead = drivers.iloc[0]
        st.info(f"**{lead.feature}** had the largest effect. Shuffling it reduced average "
                f"precision by {lead.importance:.4f} on average across five repeats.")
        note("Larger drops mean the model relied more on that input. These are overall associations. They cannot explain why a specific customer leaves.")
    else:
        st.warning("The feature importance CSV is missing from artifacts.")


settings_path = ARTIFACTS / "model_settings.json"
if not settings_path.is_file():
    st.error("Missing model_settings.json. Restore the model settings before scoring.")
    st.stop()
settings = json.loads(settings_path.read_text(encoding="utf-8"))
sample_path = ROOT / "sample.csv"
note("Demo data only. The API logs submitted account details and predictions.")
single, batch, drivers_tab = st.tabs(["Customer", "Portfolio", "Churn drivers"])

with single:
    show_customer(sample_path, settings)
with batch:
    show_portfolio(sample_path)
with drivers_tab:
    show_drivers()
