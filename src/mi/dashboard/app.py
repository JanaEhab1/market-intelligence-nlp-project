"""Market Intelligence dashboard. Owner: Nada.

Reads ONLY files in results/ (never trains models); see mi.dashboard.data.
Before the real result files exist, build mocks:  python -m mi.dashboard.mock
Run: streamlit run src/mi/dashboard/app.py

Pages (mi.dashboard.views):
  1. Overview       : sentiment split per brand, review counts and ratings
  2. Brand view     : pick a brand -> pain points, intents, keywords
  3. Competitors    : brands side by side, % negative per topic, opportunities
  4. Intent         : intent mix per brand, intent x sentiment, zero-shot metrics
  5. Model results  : the four sentiment models compared + every other metrics file
  6. Try it         : type a review and pick the sentiment, intent and topic model (a note if one can't run here)
"""
import streamlit as st

from mi.common import RESULT_FILES
from mi.dashboard import data, views

st.set_page_config(page_title="Market Intelligence: Mobile Phones", page_icon="📱", layout="wide")

with st.sidebar:
    st.title("📱 Market Intelligence")
    st.caption("Amazon reviews of unlocked mobile phones")
    real_ready = any((data.results_dir(False) / RESULT_FILES[k][0]).exists() for k in ("sentiment", "intent", "topics"))
    mock = st.toggle("Use mock data", value=not real_ready,
                     help="Mock files come from `python -m mi.dashboard.mock`: fake values in the real formats.")
    if mock:
        if not data.results_dir(True).exists():
            st.warning("No mock files yet. Run `python -m mi.dashboard.mock`.")
        st.warning("Showing **mock** data: the numbers are not real results.")
    _, source = data.reviews(mock)
    st.caption(f"Reviews from `{source}`")

pages = [
    st.Page(lambda: views.overview(mock), title="Overview", icon="📊", url_path="overview", default=True),
    st.Page(lambda: views.brand_view(mock), title="Brand view", icon="🏷️", url_path="brand"),
    st.Page(lambda: views.competitors(mock), title="Competitors", icon="⚔️", url_path="competitors"),
    st.Page(lambda: views.intent(mock), title="Intent", icon="💬", url_path="intent"),
    st.Page(lambda: views.models(mock), title="Model results", icon="🧪", url_path="models"),
    st.Page(lambda: views.try_it(mock), title="Try it", icon="✍️", url_path="try"),
]
st.navigation(pages).run()
