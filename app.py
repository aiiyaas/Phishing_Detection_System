from datetime import datetime, timezone
from uuid import uuid4

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.engine import BUNDLE, ROOT, LR, NB, scan, weights

st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{border-right:1px solid #293951}
[data-testid="stMetric"]{padding:1rem;background:#152338;border:1px solid #30445a;border-radius:12px}
h1,h2,h3{letter-spacing:-.035em} .stButton button{border-radius:9px}
</style>""", unsafe_allow_html=True)
pages = ["Dashboard", "Email Threat Scanner", "Explainable AI", "Model Analytics",
         "Dataset Analytics", "Adversarial Testing", "Scan History", "About System"]
st.sidebar.title("◈ PHISHGUARD AI")
page = st.sidebar.radio("Workspace", pages)
st.title(page)
colors = ["#42d9cb", "#a394ff"]
reference = {LR: [11175, 404, 361, 8760], NB: [11279, 300, 1029, 8092]}


@st.cache_resource
def load_release(stamp):
    return joblib.load(BUNDLE)


release = None
if BUNDLE.exists():
    try:
        release = load_release(BUNDLE.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Could not load the model release ({type(exc).__name__}). Rebuild it in this environment.")
st.sidebar.caption("● Models loaded" if release else "○ Models awaiting preparation")
st.session_state.setdefault("history", [])
st.session_state.setdefault("last", {})


def need_models():
    if not release:
        st.info("Prepare the models once in the project terminal, then refresh this page.")
        st.code("python -m src.train_models")
        st.stop()


def metrics(matrix):
    tn, fp, fn, tp = matrix
    return {"Accuracy": (tp+tn)/sum(matrix), "Precision": tp/(tp+fp),
            "Recall": tp/(tp+fn), "F1-score": 2*tp/(2*tp+fp+fn)}


def compare():
    matrices = ({n: e["cm"].ravel() for n, e in release["evaluations"].items()}
                if release else reference)
    st.caption("Current model release · held-out test set" if release else "Team-reported baseline · held-out test set")
    return matrices, pd.DataFrame({n: metrics(m) for n, m in matrices.items()}).T


def draw(fig):
    fig.update_layout(margin=dict(l=10, r=12, t=18, b=12), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


def bars(series, title):
    st.subheader(title)
    negative = series[series < 0].nsmallest(10)
    positive = series[series > 0].nlargest(10)
    values = pd.concat([negative, positive]).sort_values()
    if values.empty:
        st.info("No matching weighted terms.")
        return
    fig = go.Figure(go.Bar(y=values.index, x=values.values, orientation="h",
                           marker_color=[colors[0] if v < 0 else "#ff9878" for v in values]))
    fig.update_layout(height=max(250, 24*len(values)))
    draw(fig)


def local(result):
    bars(result["parts"], "Terms behind this prediction")
    st.caption(f"Showing up to ten terms per direction. Positive terms increase phishing log-odds. "
               f"Negative terms reduce them. Baseline {result['baseline']:.3f} plus all term contributions "
               f"equals {result['baseline'] + result['parts'].sum():.3f} log-odds.")


def outcome(result):
    return "Phishing" if result["label"] else "Legitimate"


if page == pages[0]:
    matrices, scores = compare()
    for col, (key, val) in zip(st.columns(5), [("Clean emails", "103,498")] +
                                [(k, f"{v:.2%}") for k, v in scores.loc[LR].items()]):
        col.metric(key, val)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Model performance")
        long = scores.rename_axis("Model").reset_index().melt("Model", var_name="Metric", value_name="Score")
        draw(px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                    range_y=[0, 1], color_discrete_sequence=colors))
    with right:
        st.subheader("Clean corpus")
        draw(px.pie(names=["Legitimate", "Phishing"], values=[57895, 45603], hole=.68,
                    color_discrete_sequence=colors))
    st.subheader("Security overview")
    st.write(f"Logistic Regression missed {matrices[LR][2]:,} phishing emails. Naive Bayes missed "
             f"{matrices[NB][2]:,}. Use Model Analytics to inspect the cost in false alarms.")
elif page == pages[1]:
    need_models()
    with st.form("scanner"):
        text = st.text_area("Email or message body", height=195, max_chars=100000,
                            placeholder="Paste the message as plain text…")
        choice = st.selectbox("Run model", ["Both models", LR, NB])
        submit = st.form_submit_button("Analyze Threat", type="primary")
    if submit:
        st.session_state.last = {}
        if not text.strip():
            st.warning("Enter a message first.")
        else:
            scan_id = uuid4().hex[:12]
            for name in ([LR, NB] if choice == "Both models" else [choice]):
                r = scan(release["models"][name], text)
                st.session_state.last[name] = r
                st.session_state.history.append({"Scan ID": scan_id, "Time (UTC)": datetime.now(timezone.utc).isoformat(),
                    "Model": name, "Prediction": outcome(r), "Phishing probability": r["probability"],
                    "Risk": r["risk"], "Status": "Scored" if r["matched"] else "No vocabulary match"})
    for name, r in st.session_state.last.items():
        with st.container(border=True):
            st.subheader(name)
            a, b, c = st.columns(3)
            a.metric("Prediction", outcome(r))
            b.metric("Phishing probability", f"{r['probability']:.2%}")
            c.metric("Risk level", r["risk"])
            st.caption(f"Class {r['label']} · {r['matched']} matched features · model score, calibration unverified")
            st.write("Request analyst review. Keep links and attachments unopened and verify the request through a known channel."
                     if r["risk"] != "Low" else "Low model risk. Verify unexpected requests through a known channel before acting.")
            local(r)
elif page == pages[2]:
    need_models()
    name = st.selectbox("Model", [LR, NB])
    pipe = release["models"][name]
    if name in st.session_state.last:
        local(st.session_state.last[name])
    else:
        st.info("Scan a message with this model to see its local explanation.")
    bars(pd.Series(weights(pipe)[0], index=pipe["tfidf"].get_feature_names_out()), "Global feature weights")
    st.caption("These weights describe the full vocabulary. A term contributes to a scan only when present.")
elif page == pages[3]:
    matrices, scores = compare()
    st.dataframe(scores.style.format("{:.2%}"))
    name = st.selectbox("Inspect model", [LR, NB])
    tn, fp, fn, tp = matrices[name]
    draw(px.imshow([[tn, fp], [fn, tp]], text_auto=True, x=["Legitimate", "Phishing"],
                   y=["Legitimate", "Phishing"], labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Teal"))
    st.write(f"True negatives {tn:,} · False positives {fp:,} · False negatives {fn:,} · True positives {tp:,}")
    st.caption("False positives add review workload. False negatives leave threats outside the review queue.")
    if release:
        for key, title, x, y in [("roc","ROC curve","False positive rate","True positive rate"),
                                  ("pr","Precision–recall curve","Recall","Precision")]:
            st.subheader(title)
            fig = go.Figure()
            for model, data in release["evaluations"].items():
                xs, ys = data[key]
                fig.add_scatter(x=xs, y=ys, name=model, mode="lines")
            fig.update_layout(xaxis_title=x, yaxis_title=y)
            draw(fig)
    else:
        st.info("Prepare the models to display curves from held-out probability scores.")
    path = ROOT / "source_validation_results.csv"
    if path.exists():
        st.subheader("Held-out source experiments")
        st.dataframe(pd.read_csv(path), hide_index=True)
elif page == pages[4]:
    st.caption("Team EDA · MeAJOR email corpus")
    for col, label, value in zip(st.columns(3), ["Raw records", "Clean records", "Raw columns"], ["108,685","103,498","20"]):
        col.metric(label, value)
    st.dataframe(pd.DataFrame({"Measure":["Legitimate","Phishing","Missing label","Full duplicates","Repeated bodies",
        "Repeated subjects","Conflicting bodies","Contains URL","Contains attachment"],
        "Raw count":[60650,48034,1,13,5166,40198,5,64052,1666]}), hide_index=True)
    st.write("Remove missing labels, missing or blank bodies and conflicting texts. Deduplicate bodies and convert labels to integers.")
    st.caption("Clean corpus · 57,895 legitimate / 45,603 phishing · 0 missing bodies or labels · 0 repeated bodies")
    st.subheader("Class mix by source")
    mix = pd.DataFrame({"Source":["trec5","trec6","trec7"],"Legitimate":[60.36,74.70,44.25],"Phishing":[39.64,25.30,55.75]})
    draw(px.bar(mix, x="Source", y=["Legitimate","Phishing"], labels={"value":"Share (%)"}, color_discrete_sequence=colors))
    st.caption("Reported source counts · trec5 49,583 · trec6 15,005 · trec7 44,096 (108,684 assigned records).")
elif page == pages[5]:
    need_models()
    st.write("Compare fixed synthetic messages under ordinary editing changes.")
    samples = {"Meeting reminder": ("Please review the meeting notes before Friday.", "Please read the meeting summary by Friday."),
               "Account notice": ("Please verify your account details today.", "Please confirm your account information today.")}
    base, paraphrase = samples[st.selectbox("Synthetic sample", samples)]
    st.write(base)
    if st.button("Run comparison", type="primary"):
        rows = []
        for model, pipe in release["models"].items():
            for change, variant in [("Original",base),("Case",base.upper()),("Typo",base.replace("Please","Plaese")),
                    ("Punctuation",base.rstrip(".")+"!"),("Spacing",base.replace(" ","   ")),
                    ("Formatting",base.replace(" ","\n",1)),("Paraphrase",paraphrase)]:
                r = scan(pipe, variant)
                if change == "Original":
                    start = r
                rows.append({"Model":model,"Edit":change,"Text":variant,"Prediction":outcome(r),
                             "P(phishing)":r["probability"],"Δ probability":r["probability"]-start["probability"],
                             "Class changed":r["label"] != start["label"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
elif page == pages[6]:
    st.caption("Current browser session only. History and CSV contain metadata only.")
    rows = pd.DataFrame(st.session_state.history)
    if rows.empty:
        st.info("Completed scans will appear here.")
    else:
        st.dataframe(rows.iloc[::-1], hide_index=True)
        st.download_button("Export CSV", rows.to_csv(index=False), "scan_history.csv")
        if st.button("Clear history and explanations"):
            st.session_state.history = []
            st.session_state.last = {}
            st.rerun()
else:
    st.subheader("Text-based phishing triage")
    st.write("MeAJOR → body cleaning → word and two-word TF-IDF → binary classifier → analyst review.")
    st.write("Logistic Regression combines signed evidence. Multinomial Naive Bayes combines class priors with term likelihoods. Both use only the message body.")
    st.subheader("Operational limits")
    st.write("Historical email collections, source bias and recurring templates limit transfer. Independent modern email and SMS validation is pending. A legitimate classification cannot guarantee safety. No attachment, sender or URL reputation checks are performed.")
    st.write("Risk bands are interface settings: low below 35%, review from 35% to below 80%, high from 80%. Zero recognized terms require manual review. Probabilities have not been independently calibrated.")
    st.subheader("Team responsibilities")
    st.write("Data engineer · ML engineer · Evaluation & XAI analyst · Security analyst / team lead")
