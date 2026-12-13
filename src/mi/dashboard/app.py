"""Market Intelligence dashboard. Owner: Nada.

Reads ONLY files in results/ (never trains models).
Run: streamlit run src/mi/dashboard/app.py

Planned pages:
  1. Overview      : sentiment split per brand, review counts
  2. Brand view    : pick a brand -> pain points, top keywords, topics
  3. Competitors   : brands side by side per topic
  4. Try it        : type a review -> sentiment + intent + topic (loads saved models)
  5. Model results : metrics_*.json, confusion matrices from reports/figures
"""
import streamlit as st

st.set_page_config(page_title="Market Intelligence: Mobile Phones", layout="wide")
st.title("Market Intelligence: Mobile Phones")
st.info("Dashboard under construction. See the module docstring for the planned pages.")
