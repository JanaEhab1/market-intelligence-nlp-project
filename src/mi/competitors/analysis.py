"""Competitor analysis: joins every module's results by review_id. Owner: Habiba.

Input : data/processed/clean.csv            (brand, rating)
        results/sentiment_predictions.csv   (Jana: predicted sentiment)
        results/topics.csv                  (Habiba: aspect of each review)
        results/intent_predictions.csv      (Nada: optional, used when it exists)
Output: results/competitor_summary.csv      -> columns in RESULT_FILES["competitors"]
        results/competitor_aspects.csv      brand x aspect table (strengths/weaknesses)
        results/competitor_opportunities.csv
        reports/figures/competitors_sentiment.png
        reports/figures/competitors_aspect_gap.png
        reports/figures/competitors_opportunities.png
Run   : python -m mi.competitors.analysis          (real results)
        python -m mi.competitors.analysis --mock   (results/mock + sample.csv; prints only,
                                                    writes nothing)

Questions it answers:
  - share of positive/negative reviews per brand                       -> brand_summary
  - top pain points per brand (negative reviews x aspects)             -> pain_points
  - what each brand wins/loses on vs the others                        -> aspect_table
  - opportunities: aspects with many complaints across ALL brands      -> opportunities

The "market" for a brand is every OTHER brand together (leave-one-out), so a
big brand such as Samsung is not compared with itself. A gap of +5 points on
"battery" means: the brand's battery reviews are negative 5 percentage points
more often than the battery reviews of the other brands.

Aspect "other" (no single aspect) is never a pain point, strength or
opportunity, because it says nothing about the phone.
"""
import argparse

import numpy as np
import pandas as pd

from mi.common.config import path
from mi.common.schemas import ASPECT_LABELS, RESULT_FILES

N_PAIN_POINTS = 3     # pain points listed per brand in competitor_summary.csv
MIN_CELL = 30         # a brand x aspect cell needs this many reviews to be compared
ASPECTS = [a for a in ASPECT_LABELS if a != "other"]


def readable(aspect: str) -> str:
    """'delivery_seller' -> 'delivery / seller' (the form the dashboard shows)."""
    return aspect.replace("_", " / ")


def _to_aspect(label: str) -> str:
    """Accept both 'delivery_seller' and the readable 'delivery / seller'."""
    return str(label).strip().replace(" / ", "_")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_joined(results_dir=None, reviews_file=None, model: str | None = None) -> pd.DataFrame:
    """One row per review: review_id, brand, rating, sentiment, aspect (+ intent if available).

    Reviews without a sentiment or a topic are dropped (inner join); intent is
    optional (left join, empty when the file does not exist yet).
    """
    results_dir = path("results_dir") if results_dir is None else results_dir
    reviews_file = path("processed_dir") / "clean.csv" if reviews_file is None else reviews_file

    reviews = pd.read_csv(reviews_file, usecols=["review_id", "brand", "rating"])
    sent = pd.read_csv(results_dir / RESULT_FILES["sentiment"][0])
    if sent["model"].nunique() > 1:  # several models in one file: use one of them
        chosen = model or sent["model"].value_counts().index[0]
        sent = sent[sent["model"] == chosen]
    topics = pd.read_csv(results_dir / RESULT_FILES["topics"][0])

    joined = (reviews
              .merge(sent[["review_id", "sentiment"]], on="review_id", how="inner")
              .merge(topics[["review_id", "topic_label"]], on="review_id", how="inner"))
    joined["aspect"] = joined.pop("topic_label").map(_to_aspect)

    intent_file = results_dir / RESULT_FILES["intent"][0]
    if intent_file.exists():
        intent = pd.read_csv(intent_file, usecols=["review_id", "intent"])
        joined = joined.merge(intent, on="review_id", how="left")
    return joined


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def brand_summary(joined: pd.DataFrame, k: int = N_PAIN_POINTS) -> pd.DataFrame:
    """competitor_summary.csv: one row per brand, columns of RESULT_FILES["competitors"]."""
    rows = []
    for brand, g in joined.groupby("brand"):
        pains = pain_points(joined, brand, k=k)["aspect"].map(readable)
        rows.append({
            "brand": brand,
            "n_reviews": len(g),
            "pct_positive": round(100 * (g["sentiment"] == "positive").mean(), 1),
            "pct_negative": round(100 * (g["sentiment"] == "negative").mean(), 1),
            "avg_rating": round(g["rating"].mean(), 2),
            "top_pain_points": "; ".join(pains),
        })
    out = pd.DataFrame(rows, columns=RESULT_FILES["competitors"][1])
    return out.sort_values("n_reviews", ascending=False, ignore_index=True)


def pain_points(joined: pd.DataFrame, brand: str, k: int = 5) -> pd.DataFrame:
    """The aspects that cause most of `brand`'s negative reviews, largest first.

    Columns: aspect, negative_reviews, share_of_negatives (% of the brand's
    negative reviews that are about this aspect), pct_negative (% of the brand's
    reviews on this aspect that are negative).
    """
    g = joined[joined["brand"] == brand]
    neg = g[(g["sentiment"] == "negative") & (g["aspect"] != "other")]
    counts = neg["aspect"].value_counts()
    counts = counts[counts > 0]
    # ties: alphabetical, so the result does not depend on row order
    counts = counts.sort_index().sort_values(ascending=False, kind="stable").head(k)
    n_neg = max(int((g["sentiment"] == "negative").sum()), 1)
    per_aspect = g.groupby("aspect").size()
    return pd.DataFrame({
        "aspect": counts.index,
        "negative_reviews": counts.values,
        "share_of_negatives": (100 * counts.values / n_neg).round(1),
        "pct_negative": (100 * counts.values / per_aspect.reindex(counts.index).values).round(1),
    })


def aspect_table(joined: pd.DataFrame, min_cell: int = MIN_CELL) -> pd.DataFrame:
    """Brand x aspect: how negative the brand is on each aspect compared with the others.

    gap_pp = brand % negative - market % negative (market = all OTHER brands),
    in percentage points. Positive gap = weakness, negative gap = strength.
    Cells with fewer than `min_cell` reviews get no gap (too few to compare).
    """
    data = joined[joined["aspect"] != "other"].assign(neg=lambda d: d["sentiment"] == "negative",
                                                      pos=lambda d: d["sentiment"] == "positive")
    cell = data.groupby(["brand", "aspect"]).agg(n_reviews=("neg", "size"),
                                                 n_negative=("neg", "sum"),
                                                 n_positive=("pos", "sum")).reset_index()
    total = data.groupby("aspect").agg(t_reviews=("neg", "size"), t_negative=("neg", "sum"))
    cell = cell.join(total, on="aspect")
    other_reviews = cell["t_reviews"] - cell["n_reviews"]
    cell["pct_negative"] = (100 * cell["n_negative"] / cell["n_reviews"]).round(1)
    cell["pct_positive"] = (100 * cell["n_positive"] / cell["n_reviews"]).round(1)
    cell["market_pct_negative"] = (100 * (cell["t_negative"] - cell["n_negative"])
                                   / other_reviews.where(other_reviews > 0)).round(1)
    cell["gap_pp"] = (cell["pct_negative"] - cell["market_pct_negative"]).round(1)
    cell.loc[cell["n_reviews"] < min_cell, "gap_pp"] = np.nan

    cell["verdict"] = ""
    for brand, g in cell.dropna(subset=["gap_pp"]).groupby("brand"):
        worst, best = g["gap_pp"].idxmax(), g["gap_pp"].idxmin()
        if cell.at[worst, "gap_pp"] > 0:
            cell.at[worst, "verdict"] = "biggest weakness"
        if cell.at[best, "gap_pp"] < 0:
            cell.at[best, "verdict"] = "biggest strength"
    cols = ["brand", "aspect", "n_reviews", "pct_positive", "pct_negative",
            "market_pct_negative", "gap_pp", "verdict"]
    return cell[cols].sort_values(["brand", "aspect"], ignore_index=True)


def opportunities(joined: pd.DataFrame, k: int = N_PAIN_POINTS) -> pd.DataFrame:
    """Aspects that many customers of ALL brands complain about.

    An aspect is an opportunity when it has many negative reviews in total AND
    is a top-k pain point for many brands: a brand that gets it right can win
    customers from everyone else. With intent results, also counts the reviews
    with intent "suggestion" (customers saying what they want).
    """
    data = joined[joined["aspect"] != "other"]
    neg = data[data["sentiment"] == "negative"]
    out = pd.DataFrame({"aspect": ASPECTS})
    out["negative_reviews"] = out["aspect"].map(neg["aspect"].value_counts()).fillna(0).astype(int)
    out["pct_negative"] = out["aspect"].map(
        (100 * data.groupby("aspect")["sentiment"].apply(lambda s: (s == "negative").mean())).round(1))
    top = {b: set(pain_points(joined, b, k=k)["aspect"]) for b in joined["brand"].unique()}
    out["brands_with_it_in_top"] = [sum(a in t for t in top.values()) for a in out["aspect"]]
    if "intent" in data:
        sugg = data[data["intent"] == "suggestion"]["aspect"].value_counts()
        out["suggestions"] = out["aspect"].map(sugg).fillna(0).astype(int)
    out = out[out["negative_reviews"] > 0]
    return out.sort_values(["negative_reviews", "aspect"], ascending=[False, True], ignore_index=True)


# ---------------------------------------------------------------------------
# Figures (static PNGs for the report and slides)
# ---------------------------------------------------------------------------
NEG, NEU, POS = "#ec4647", "#bdbdbd", "#257de0"   # red / gray / blue
INK, INK_2 = "#191919", "#666666"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=INK_2, labelcolor=INK)


def plot_sentiment(summary: pd.DataFrame, joined: pd.DataFrame, file) -> None:
    """Stacked bars: share of negative / neutral / positive reviews per brand."""
    import matplotlib.pyplot as plt

    order = summary.sort_values("pct_positive")["brand"].tolist()
    share = (pd.crosstab(joined["brand"], joined["sentiment"], normalize="index")
             .reindex(index=order, columns=["negative", "neutral", "positive"], fill_value=0) * 100)
    n = summary.set_index("brand")["n_reviews"]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(order) + 1.2))
    left = np.zeros(len(order))
    for col, color in (("negative", NEG), ("neutral", NEU), ("positive", POS)):
        ax.barh(order, share[col], left=left, color=color, edgecolor="white", linewidth=2,
                height=0.72, label=col)
        left += share[col].values
    ax.set_yticks(range(len(order)), [f"{b} ({n[b]:,})" for b in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the brand's reviews (predicted sentiment)", color=INK_2)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(file, dpi=150)
    plt.close(fig)


def plot_aspect_gap(table: pd.DataFrame, summary: pd.DataFrame, file) -> None:
    """Heatmap brand x aspect of gap_pp: red = more negative than the others, blue = less."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    brands = summary.sort_values("n_reviews", ascending=False)["brand"].tolist()
    grid = table.pivot(index="brand", columns="aspect", values="gap_pp").reindex(index=brands, columns=ASPECTS)
    lim = max(5.0, float(np.nanmax(np.abs(grid.values))) if grid.notna().any().any() else 5.0)
    cmap = LinearSegmentedColormap.from_list("gap", ["#1b64be", "#efefef", "#dc3c3d"]).with_extremes(bad="white")
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(brands) + 1.6))
    im = ax.imshow(np.ma.masked_invalid(grid.values), cmap=cmap, aspect="auto",
                   norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * lim else INK)
    ax.set_xticks(range(len(ASPECTS)), [readable(a) for a in ASPECTS], rotation=30, ha="right")
    ax.set_yticks(range(len(brands)), brands)
    ax.set_xticks(np.arange(-0.5, len(ASPECTS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(brands)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.6)
    bar.set_label("% negative vs. other brands (points)\nred = weakness, blue = strength", color=INK_2)
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(file, dpi=150)
    plt.close(fig)


def plot_opportunities(opp: pd.DataFrame, n_brands: int, file) -> None:
    """Bars: negative reviews per aspect over all brands, labelled with how many brands share it."""
    import matplotlib.pyplot as plt

    opp = opp.sort_values("negative_reviews")
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(opp) + 1.2))
    ax.barh([readable(a) for a in opp["aspect"]], opp["negative_reviews"], color=POS, height=0.62)
    pad = 0.01 * opp["negative_reviews"].max()
    for y, (n, b) in enumerate(zip(opp["negative_reviews"], opp["brands_with_it_in_top"])):
        ax.text(n + pad, y, f"{n:,}  (top-{N_PAIN_POINTS} pain point for {b}/{n_brands} brands)",
                va="center", fontsize=8, color=INK)
    ax.set_xlim(0, opp["negative_reviews"].max() * 1.65)
    ax.set_xlabel("negative reviews, all brands", color=INK_2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(file, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------
def run(joined: pd.DataFrame, results_dir, figures_dir) -> dict[str, pd.DataFrame]:
    """Compute every table, write the CSVs and figures, return the tables."""
    import matplotlib

    matplotlib.use("Agg")
    summary = brand_summary(joined)
    table = aspect_table(joined)
    opp = opportunities(joined)

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_dir / RESULT_FILES["competitors"][0], index=False)
    table.to_csv(results_dir / "competitor_aspects.csv", index=False)
    opp.to_csv(results_dir / "competitor_opportunities.csv", index=False)
    plot_sentiment(summary, joined, figures_dir / "competitors_sentiment.png")
    plot_aspect_gap(table, summary, figures_dir / "competitors_aspect_gap.png")
    plot_opportunities(opp, joined["brand"].nunique(), figures_dir / "competitors_opportunities.png")
    return {"summary": summary, "aspects": table, "opportunities": opp}


def main() -> None:
    ap = argparse.ArgumentParser(description="Competitor analysis from the results/ files.")
    ap.add_argument("--mock", action="store_true",
                    help="use results/mock and data/sample/sample.csv; print only, write nothing")
    ap.add_argument("--model", help="sentiment model to use if the file has several")
    args = ap.parse_args()

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    if args.mock:
        joined = load_joined(path("results_dir") / "mock", path("sample_file"), args.model)
        print(f"MOCK run on {len(joined):,} reviews (numbers are not real)\n")
        print(brand_summary(joined).to_string(index=False))
        print("\nOpportunities:\n" + opportunities(joined).to_string(index=False))
        return

    joined = load_joined(model=args.model)
    has_intent = "intent" in joined and joined["intent"].notna().any()
    print(f"{len(joined):,} reviews, {joined['brand'].nunique()} brands; "
          f"intent results {'used' if has_intent else 'not available yet'}")
    out = run(joined, path("results_dir"), path("figures_dir"))
    print("\n" + out["summary"].to_string(index=False))
    print("\nOpportunities:\n" + out["opportunities"].to_string(index=False))
    strong = out["aspects"][out["aspects"]["verdict"] != ""]
    print("\nStrengths and weaknesses vs. the other brands:\n"
          + strong[["brand", "aspect", "n_reviews", "pct_negative", "market_pct_negative", "gap_pp", "verdict"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
