"""Part E4: Streamlit care console with Airtel-themed UI."""
import json
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_store

st.set_page_config(page_title="Airtel Care & Retention Desk", page_icon="📱", layout="centered")


@st.cache_resource
def load_rag_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    articles_df = pd.read_csv("data/kb_articles.csv", dtype=str, keep_default_na=False)
    store = build_store(articles_df, choice["strategy"])
    return store, choice


st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #e40000 0%, #990000 100%);
        color: #ffffff;
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        box-shadow: 0 6px 18px rgba(180, 0, 0, 0.18);
        margin-bottom: 1rem;
    }
    .hero-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.4rem;
    }
    .hero-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
    }
    .online-pill {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.45);
        color: #ffffff;
        padding: 0.25rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.92;
        margin: 0;
    }
    .info-card {
        background: #fff7f7;
        border: 1px solid #f2d7d7;
        border-left: 5px solid #e40000;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.2rem;
        color: #2b1d1d;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    div.stButton > button[kind="primary"],
    div[data-testid="stButton"] > button[key="ask"] {
        background-color: #e40000;
        color: white;
        border-radius: 10px;
        border: none;
        font-weight: 600;
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Airtel Care & Retention Desk")

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-header">
            <span class="hero-title">Care Virtual Assistant</span>
            <span class="online-pill">Online</span>
        </div>
        <p class="hero-sub">Policy-grounded answers &amp; intelligent telecom support</p>
    </div>
    <div class="info-card">
        <strong>Ask about Airtel policies &amp; support:</strong>
        Plan Upgrades &amp; Downgrades &bull; Postpaid Data Rollover &bull;
        Fibre Router Replacement &amp; Outage Credits &bull; Duplicate Charge Refunds &bull;
        International Roaming &bull; SIM Activation &amp; Number Porting &bull;
        Early Closure &amp; Autopay Discounts
    </div>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

store, choice = load_rag_resources()

EXAMPLES = [
    "What is the early closure fee on a two year contract?",
    "How does postpaid data rollover work?",
    "My router is faulty after 40 days. How much will a replacement cost?",
    "How long does a refund of a double charge take?",
]

st.caption("Example questions you can try:")
for idx, ex in enumerate(EXAMPLES):
    if st.button(f"Example: {ex}", key=f"ex_{idx}", use_container_width=True):
        st.session_state["question"] = ex

question = st.text_input(
    "Ask the care desk",
    key="question",
    placeholder="Ask any Airtel policy question (e.g., billing, router, SIM, or retention)...",
)

if st.button("Ask", key="ask", type="primary", use_container_width=True):
    decision = guard(question)
    if decision != "allow":
        msg = f"Blocked: {decision}"
        st.warning(msg)
        st.session_state.history.append({"question": question, "outcome": msg})
    else:
        ans = answer_question(
            question,
            store,
            k=choice["k"],
            threshold=choice["threshold"],
        )
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
        st.session_state.history.append({"question": question, "outcome": ans})

st.sidebar.markdown("### Session History")
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
    st.sidebar.divider()
