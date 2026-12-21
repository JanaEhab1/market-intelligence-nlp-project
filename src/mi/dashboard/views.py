"""The dashboard pages. Owner: Nada. Each function draws one page; app.py wires them up.

Colours follow one fixed scheme across all pages:
  sentiment -> diverging: red (negative) / neutral grey / blue (positive)
  intents and models -> categorical slots in a fixed order, "other" always grey
  heatmaps -> one blue ramp, light (low) to dark (high)
"""
import altair as alt
import pandas as pd
import streamlit as st

from mi.common import path
from mi.common.schemas import INTENT_LABELS, SENTIMENT_LABELS
from mi.dashboard import data

SENTIMENT_COLORS = {"negative": "#ec4647", "neutral": "#a3a3a3", "positive": "#257de0"}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_GREY = "#a3a3a3"
INTENT_COLORS = {label: (OTHER_GREY if label == "other" else CATEGORICAL[i]) for i, label in enumerate(INTENT_LABELS)}
SENTIMENT_MODELS = ["rnn", "bilstm", "gru", "hmm"]
MODEL_NAMES = {"rnn": "RNN", "bilstm": "BiLSTM", "gru": "GRU", "hmm": "HMM"}


def _scale(mapping: dict) -> alt.Scale:
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


def _missing(what: str) -> None:
    st.info(f"**{what}** is not available yet. Use the mock data in the sidebar to preview this.")


def _share(df: pd.DataFrame, by: str, col: str) -> pd.DataFrame:
    """Count and percentage of each value of `col` within each group `by`."""
    out = df.groupby([by, col]).size().rename("reviews").reset_index()
    out["share"] = out["reviews"] / out.groupby(by)["reviews"].transform("sum")
    return out


def _brands(df: pd.DataFrame, min_reviews: int) -> list[str]:
    counts = df["brand"].value_counts()
    return list(counts[counts >= min_reviews].index)


def confusion_chart(metrics: dict, title: str, height: int = 230) -> alt.Chart:
    """Row-normalised confusion matrix (each true class sums to 100%), counts in the tooltip."""
    labels, cm = metrics["labels"], metrics["confusion_matrix"]
    rows = []
    for i, true in enumerate(labels):
        total = max(sum(cm[i]), 1)
        for j, pred in enumerate(labels):
            rows.append({"true": true, "predicted": pred, "count": cm[i][j], "pct": cm[i][j] / total})
    cells = pd.DataFrame(rows)
    base = alt.Chart(cells, title=title).encode(
        x=alt.X("predicted:N", sort=labels, title="predicted"),
        y=alt.Y("true:N", sort=labels, title="true"))
    rect = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("pct:Q", scale=alt.Scale(range=["#eef5fe", "#0e3d7e"], domain=[0, 1]), legend=None),
        tooltip=["true", "predicted", "count", alt.Tooltip("pct:Q", format=".0%", title="share of true class")])
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text("pct:Q", format=".0%"),
        color=alt.condition("datum.pct > 0.5", alt.value("white"), alt.value("#191919")))
    return (rect + text).properties(height=height)


# ----------------------------------------------------------------- 1. Overview
def overview(mock: bool) -> None:
    st.header("Overview")
    df = data.joined(mock)
    if df is None:
        _missing("The review table")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(df):,}")
    c2.metric("Brands", df["brand"].nunique())
    c3.metric("Positive", f"{(df['sentiment'] == 'positive').mean():.0%}")
    c4.metric("Average rating", f"{df['rating'].mean():.2f} ★")

    min_reviews = st.slider("Only brands with at least this many reviews", 1, 500, 5 if mock else 500)
    brands = _brands(df, min_reviews)
    share = _share(df[df["brand"].isin(brands)], "brand", "sentiment")
    order = (share[share["sentiment"] == "positive"].sort_values("share", ascending=False)["brand"].tolist())
    st.subheader("Sentiment share per brand")
    chart = alt.Chart(share).mark_bar(stroke="white", strokeWidth=2).encode(
        y=alt.Y("brand:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False)),  # name every brand
        x=alt.X("share:Q", stack="normalize", axis=alt.Axis(format="%"), title="share of reviews"),
        color=alt.Color("sentiment:N", scale=_scale(SENTIMENT_COLORS), sort=SENTIMENT_LABELS,
                        legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("sentiment_order:Q"),
        tooltip=["brand", "sentiment", "reviews", alt.Tooltip("share:Q", format=".1%")],
    ).transform_calculate(sentiment_order="indexof(['negative','neutral','positive'], datum.sentiment)")
    st.altair_chart(chart.properties(height=max(200, 24 * len(brands))), width="stretch")

    st.subheader("Reviews and rating per brand")
    table = (df[df["brand"].isin(brands)].groupby("brand")
             .agg(reviews=("review_id", "size"), avg_rating=("rating", "mean"), avg_price=("price", "mean"))
             .sort_values("reviews", ascending=False).round(2))
    st.dataframe(table, width="stretch")


# --------------------------------------------------------------- 2. Brand view
def brand_view(mock: bool) -> None:
    st.header("Brand view")
    df = data.joined(mock)
    if df is None:
        _missing("The review table")
        return
    brand = st.selectbox("Brand", df["brand"].value_counts().index)
    b = df[df["brand"] == brand]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(b):,}")
    c2.metric("Average rating", f"{b['rating'].mean():.2f} ★",
              delta=f"{b['rating'].mean() - df['rating'].mean():+.2f} vs all brands")
    c3.metric("Positive", f"{(b['sentiment'] == 'positive').mean():.0%}")
    c4.metric("Negative", f"{(b['sentiment'] == 'negative').mean():.0%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Pain points")
        st.caption("Topics of this brand's negative reviews")
        if "topic_label" in b:
            pains = b[b["sentiment"] == "negative"]["topic_label"].value_counts().head(8).rename_axis("topic")
            pains = pains.rename("negative reviews").reset_index()
            st.altair_chart(alt.Chart(pains).mark_bar(color=SENTIMENT_COLORS["negative"],
                                                      cornerRadiusEnd=4).encode(
                y=alt.Y("topic:N", sort="-x", title=None), x=alt.X("negative reviews:Q"),
                tooltip=["topic", "negative reviews"]), width="stretch")
        else:
            _missing("topics.csv")
    with right:
        st.subheader("What reviewers want")
        st.caption("Intent of this brand's reviews")
        if "intent" in b:
            counts = b["intent"].value_counts().reindex(INTENT_LABELS, fill_value=0).rename_axis("intent")
            counts = counts.rename("reviews").reset_index()
            st.altair_chart(alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("intent:N", sort=INTENT_LABELS, title=None), x="reviews:Q",
                color=alt.Color("intent:N", scale=_scale(INTENT_COLORS), legend=None),
                tooltip=["intent", "reviews"]), width="stretch")
        else:
            _missing("intent_predictions.csv")

    st.subheader("Keywords")
    kw = data.keywords(mock)
    if kw is None or brand not in kw:
        _missing("keywords.json")
    else:
        k1, k2 = st.columns(2)
        for col, polarity in [(k1, "positive"), (k2, "negative")]:
            words = pd.DataFrame(kw[brand].get(polarity, []), columns=["keyword", "score"])
            col.markdown(f"**In {polarity} reviews**")
            col.dataframe(words, hide_index=True, width="stretch")

    with st.expander("Read some negative reviews"):
        for text in b[b["sentiment"] == "negative"]["review_text"].head(5):
            st.markdown(f"> {text[:500]}")


# -------------------------------------------------------------- 3. Competitors
def competitors(mock: bool) -> None:
    st.header("Competitors")
    summary = data.result("competitors", mock)
    if summary is None:
        _missing("competitor_summary.csv")
    else:
        st.subheader("Brands side by side")
        st.dataframe(summary.sort_values("n_reviews", ascending=False), hide_index=True, width="stretch",
                     column_config={
                         "pct_positive": st.column_config.ProgressColumn("% positive", min_value=0, max_value=100,
                                                                         format="%.1f%%"),
                         "pct_negative": st.column_config.ProgressColumn("% negative", min_value=0, max_value=100,
                                                                         format="%.1f%%"),
                         "avg_rating": st.column_config.NumberColumn("avg rating", format="%.2f ★"),
                         "top_pain_points": "top pain points"})

    df = data.joined(mock)
    if df is None or "topic_label" not in df:
        _missing("topics.csv")
        return
    st.subheader("Where each brand loses: % negative reviews per topic")
    min_reviews = st.slider("Only brands with at least this many reviews", 1, 500, 20 if mock else 500,
                            key="comp_min")
    sub = df[df["brand"].isin(_brands(df, min_reviews))]
    grid = (sub.groupby(["brand", "topic_label"])
            .agg(reviews=("review_id", "size"), negative=("sentiment", lambda s: (s == "negative").mean()))
            .reset_index())
    heat = alt.Chart(grid).mark_rect(stroke="white", strokeWidth=2).encode(
        x=alt.X("topic_label:N", title=None), y=alt.Y("brand:N", title=None),
        color=alt.Color("negative:Q", scale=alt.Scale(range=["#eef5fe", "#0e3d7e"], domain=[0, 1]),
                        legend=alt.Legend(format="%", title="% negative")),
        tooltip=["brand", alt.Tooltip("topic_label:N", title="topic"), "reviews",
                 alt.Tooltip("negative:Q", format=".0%", title="% negative")])
    st.altair_chart(heat.properties(height=max(200, 26 * sub["brand"].nunique())), width="stretch")

    st.subheader("Opportunities: topics with the most complaints across all brands")
    neg = df[df["sentiment"] == "negative"]
    opp = neg["topic_label"].value_counts().rename_axis("topic").rename("negative reviews").reset_index()
    opp["brands affected"] = opp["topic"].map(neg.groupby("topic_label")["brand"].nunique())
    st.dataframe(opp, hide_index=True, width="stretch")


# ------------------------------------------------------------------- 4. Intent
def intent(mock: bool) -> None:
    st.header("Intent")
    st.caption("What each review is for, from the zero-shot Transformer (facebook/bart-large-mnli).")
    df = data.joined(mock)
    if df is None or "intent" not in df:
        _missing("intent_predictions.csv")
        return
    counts = df["intent"].value_counts().reindex(INTENT_LABELS, fill_value=0)
    cols = st.columns(len(INTENT_LABELS))
    for col, label in zip(cols, INTENT_LABELS):
        col.metric(label, f"{counts[label] / max(counts.sum(), 1):.0%}", help=f"{counts[label]:,} reviews")

    st.subheader("Intent mix per brand")
    min_reviews = st.slider("Only brands with at least this many reviews", 1, 500, 20 if mock else 500,
                            key="intent_min")
    share = _share(df[df["brand"].isin(_brands(df, min_reviews))], "brand", "intent")
    st.altair_chart(alt.Chart(share).mark_bar(stroke="white", strokeWidth=2).encode(
        y=alt.Y("brand:N", title=None), x=alt.X("share:Q", stack="normalize", axis=alt.Axis(format="%"),
                                                 title="share of reviews"),
        color=alt.Color("intent:N", scale=_scale(INTENT_COLORS), sort=INTENT_LABELS,
                        legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("intent_order:Q"),
        tooltip=["brand", "intent", "reviews", alt.Tooltip("share:Q", format=".1%")],
    ).transform_calculate(intent_order=f"indexof({INTENT_LABELS}, datum.intent)"), width="stretch")

    st.subheader("Intent × sentiment")
    st.dataframe(pd.crosstab(df["intent"], df["sentiment"]).reindex(index=INTENT_LABELS, columns=SENTIMENT_LABELS,
                                                                   fill_value=0), width="stretch")
    m = data.metrics(mock).get("intent_zeroshot")
    if m:
        st.subheader("How good is it? (hand-labelled test reviews)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{m['accuracy']:.1%}")
        c2.metric("Macro-F1", f"{m['macro_f1']:.3f}")
        c3.metric("Test reviews", m["n_test"])
        st.altair_chart(confusion_chart(m, "Zero-shot intent", height=280), width="stretch")


# ----------------------------------------------------------- 5. Model results
def models(mock: bool) -> None:
    st.header("Model results")
    all_metrics = data.metrics(mock)
    st.subheader("Sentiment: four models on the same test set")
    rows = []
    for model in SENTIMENT_MODELS:
        m = all_metrics.get(f"sentiment_{model}")
        if m is None:
            rows.append({"model": MODEL_NAMES[model], "status": "not trained yet"})
            continue
        row = {"model": MODEL_NAMES[model], "status": "mock" if m.get("mock") else "done",
               "test reviews": m["n_test"], "accuracy": m["accuracy"], "macro-F1": m["macro_f1"]}
        for label in SENTIMENT_LABELS:
            row[f"F1 {label}"] = m["per_class"][label]["f1-score"]
        rows.append(row)
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in table.columns if c in ("accuracy", "macro-F1") or c.startswith("F1 ")})
    st.caption("Macro-F1 matters more than accuracy here: only ~9% of reviews are neutral, "
               "so a model can score high accuracy while missing most neutral reviews.")

    done = table.dropna(subset=["macro-F1"]) if "macro-F1" in table else table.iloc[0:0]
    if len(done):
        model_colors = {MODEL_NAMES[m]: CATEGORICAL[i] for i, m in enumerate(SENTIMENT_MODELS)}
        c1, c2 = st.columns(2)
        for col, measure in [(c1, "macro-F1"), (c2, "accuracy")]:
            col.altair_chart(alt.Chart(done, title=measure).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("model:N", sort=list(model_colors), title=None),
                x=alt.X(f"{measure}:Q", scale=alt.Scale(domain=[0, 1]), title=None),
                color=alt.Color("model:N", scale=_scale(model_colors), legend=None),
                tooltip=["model", alt.Tooltip(f"{measure}:Q", format=".3f")]), width="stretch")

        st.subheader("Confusion matrices (row = true class, % of that class)")
        cols = st.columns(2)
        shown = [m for m in SENTIMENT_MODELS if f"sentiment_{m}" in all_metrics]
        for i, model in enumerate(shown):
            cols[i % 2].altair_chart(confusion_chart(all_metrics[f"sentiment_{model}"], MODEL_NAMES[model]),
                                     width="stretch")

    others = {k: v for k, v in all_metrics.items() if not k.startswith("sentiment_")}
    if others:
        st.subheader("Other models")
        for name, m in others.items():
            with st.expander(f"{m['module']} / {m['model']}: accuracy {m['accuracy']:.1%}, "
                             f"macro-F1 {m['macro_f1']:.3f} (n={m['n_test']})"):
                st.altair_chart(confusion_chart(m, name, height=320), width="stretch")


# ------------------------------------------------------------------- 6. Try it
# Sentiment model -> its file in models/ (committed to git). The page never trains anything:
# a model whose file is missing stays in the list, with a note.
SENTIMENT_FILES = {
    "rnn": "sentiment_rnn.pt",
    "bilstm": "sentiment_bilstm.pt",
    "gru": "sentiment_gru.pt",
    "hmm": "sentiment_hmm.pkl",
}
INTENT_MODELS = {"zeroshot": "Zero-shot Transformer"}  # the project's only intent model
TOPIC_MODELS = {"bertopic": "BERTopic Transformer"}  # the project's only topic model


def _sentiment_module(name: str):
    """The code of one sentiment model. All four have the same load(file) and predict(model, texts)."""
    from mi.sentiment import gru, hmm, lstm, rnn

    return {"rnn": rnn, "bilstm": lstm, "gru": gru, "hmm": hmm}[name]


@st.cache_resource(show_spinner="Loading the sentiment model...")
def _sentiment_model(name: str, file: str, mtime: float):
    """Load once per model; `mtime` makes Streamlit reload it when the file changes."""
    return _sentiment_module(name).load(file)


@st.cache_resource(show_spinner="Loading the zero-shot model (1.6 GB the first time)...")
def _zero_shot():
    from mi.intent import classify

    return classify.get_pipeline()


def _try_sentiment(text: str) -> None:
    st.subheader("Sentiment")
    name = st.selectbox("Sentiment model", SENTIMENT_MODELS, format_func=MODEL_NAMES.get)
    file_name = SENTIMENT_FILES[name]
    file = path("models_dir") / file_name
    if not file.exists():
        st.info(f"**{MODEL_NAMES[name]}** can't run live on this computer: its trained file `{file_name}` "
                f"is not in `models/`. Its test scores are on the *Model results* page.")
    elif text.strip():
        model = _sentiment_model(name, str(file), file.stat().st_mtime)
        labels, conf = _sentiment_module(name).predict(model, [text])  # each one lower-cases the text itself
        note = " (the HMM compares average scores per word, so its confidence is always low)" if name == "hmm" else ""
        st.metric("Sentiment", labels[0], help=f"confidence {conf[0]:.0%}{note}")


def _try_intent(text: str) -> None:
    from mi.intent import classify

    st.subheader("Intent")
    st.selectbox("Intent model", list(INTENT_MODELS), format_func=INTENT_MODELS.get)
    settings = classify.load_settings()  # the v2 settings chosen on the dev labels
    if st.button("Run the intent model") and text.strip():
        scores = classify.score([text], settings["template"], pipe=_zero_shot(),
                                multi_label=settings["multi_label"])[0]
        # Remember the result: choosing another sentiment model reruns the page.
        st.session_state["try_intent"] = (text, scores)
    scored_text, scores = st.session_state.get("try_intent", (None, None))
    if scored_text != text:  # nothing run yet, or the review was edited since
        return
    label, conf = classify.decide([scores], settings["threshold"], settings["rare_threshold"])
    st.metric("Intent", label[0], help=f"confidence {conf[0]:.0%}")
    st.caption(f"Each intent is scored on its own; below {settings['threshold']:.0%} for all "
               "of them, the review counts as \"other\".")
    bars = pd.DataFrame({"intent": list(scores), "score": list(scores.values())})
    st.altair_chart(alt.Chart(bars).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("intent:N", sort="-x", title=None), x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("intent:N", scale=_scale(INTENT_COLORS), legend=None),
        tooltip=["intent", alt.Tooltip("score:Q", format=".2f")]), width="stretch")


def _try_topic() -> None:
    """BERTopic groups all reviews at once and its fitted model was not saved, so there is
    nothing to run on one new review: the button only says where its results are."""
    st.subheader("Topic")
    st.selectbox("Topic model", list(TOPIC_MODELS), format_func=TOPIC_MODELS.get)
    if st.button("Run topic model"):
        st.info("Not available live. See the topic results in *Brand view*.")


def try_it(mock: bool) -> None:
    st.header("Try it")
    st.caption("Type a review, choose a model for each task and see what it says.")
    text = st.text_area("Review", "The screen is great but the battery dies before lunch. "
                                  "I wish it had a bigger battery like my old Galaxy.")
    c1, c2, c3 = st.columns(3)
    with c1:
        _try_sentiment(text)
    with c2:
        _try_intent(text)
    with c3:
        _try_topic()
