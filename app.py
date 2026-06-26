"""Streamlit sandbox demo for the Redrob Intelligent Candidate Ranker.

Satisfies the hackathon's sandbox requirement (Section 10.5): a hosted
environment that accepts a small candidate sample (<=100), runs the ranking
system end-to-end on CPU within the compute budget, and shows the ranked CSV.

Run locally:      streamlit run app.py
Deploy:           push the repo to Streamlit Cloud or a HuggingFace Space.
"""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker.config import DEFAULT_CONFIG, Config  # noqa: E402
from redrob_ranker.jd import RELEASED_JD_PROFILE  # noqa: E402
from redrob_ranker.pipeline import rank_candidates  # noqa: E402

st.set_page_config(page_title="Redrob Intelligent Ranker", layout="wide")
st.title("🔎 Redrob Intelligent Candidate Ranker")
st.caption(
    "Ranks candidates the way a careful recruiter would — by role & career "
    "evidence, trustworthy skills, semantic fit and real availability — while "
    "defending against keyword-stuffers and impossible honeypot profiles. "
    "Fully offline, CPU-only."
)

with st.expander("What role are we ranking for?"):
    p = RELEASED_JD_PROFILE
    st.markdown(
        f"**{p.title}** · experience band **{p.exp_min:.0f}–{p.exp_max:.0f} yrs** "
        f"(ideal {p.exp_ideal_lo:.0f}–{p.exp_ideal_hi:.0f}) · "
        f"must-have clusters: `{', '.join(p.must_have_clusters)}`"
    )

st.subheader("1. Provide candidates")
src = st.radio("Input", ["Use bundled sample", "Upload JSONL (≤100 rows)"], horizontal=True)

candidates_text = None
if src == "Upload JSONL (≤100 rows)":
    up = st.file_uploader("candidates .jsonl (one JSON object per line)", type=["jsonl", "json", "txt"])
    if up is not None:
        candidates_text = up.read().decode("utf-8")
else:
    sample = Path(__file__).parent / "sample_input.jsonl"
    if sample.exists():
        candidates_text = sample.read_text(encoding="utf-8")
        st.info(f"Loaded bundled sample with {len(candidates_text.strip().splitlines())} candidates.")
    else:
        st.warning("No bundled sample found. Upload a JSONL file instead.")

top_k = st.slider("How many to rank", 5, 100, 25)

st.subheader("2. Rank")
if st.button("Rank candidates", type="primary") and candidates_text:
    lines = [l for l in candidates_text.splitlines() if l.strip()][:100]
    tmp = Path(__file__).parent / "_uploaded_sample.jsonl"
    tmp.write_text("\n".join(lines), encoding="utf-8")

    cfg = Config(top_k=min(top_k, len(lines)))
    with st.spinner("Reading profiles and ranking..."):
        rows = rank_candidates(tmp, cfg=cfg, verbose=False)
    tmp.unlink(missing_ok=True)

    df = pd.DataFrame(rows)[["rank", "candidate_id", "score", "reasoning"]]
    st.success(f"Ranked {len(lines)} candidates. Showing top {len(df)}.")
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_buf = StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button("⬇️ Download ranking CSV", csv_buf.getvalue(),
                       file_name="submission_sample.csv", mime="text/csv")
elif not candidates_text:
    st.stop()
